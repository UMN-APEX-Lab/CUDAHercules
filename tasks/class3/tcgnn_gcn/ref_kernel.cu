/*
 * TC-GNN Reference SpMM Kernel
 * WMMA 16x16x8 TF32 Tensor Core accelerated SpMM (ATC'23)
 */

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdio.h>
#include <vector>

#define BLK_H 16
#define BLK_W 8
#define WPB 8

using namespace nvcuda;

__global__ void spmm_forward_cuda_kernel(
    const int * __restrict__ nodePointer,
    const int *__restrict__ edgeList,
    const int *__restrict__ blockPartition,
    const int *__restrict__ edgeToColumn,
    const int *__restrict__ edgeToRow,
    const int numNodes,
    const int numEdges,
    const int embedding_dim,
    const float *__restrict__ input,
    float *output
) {
    const unsigned bid = blockIdx.x;
    const unsigned wid = threadIdx.y;
    const unsigned laneid = threadIdx.x;
    const unsigned tid = threadIdx.y * blockDim.x + laneid;
    const unsigned warpSize = blockDim.x;
    const unsigned threadPerBlock = blockDim.x * blockDim.y;

    const unsigned dimTileNum = (embedding_dim + BLK_H - 1) / BLK_H;
    const unsigned nIdx_start = bid * BLK_H;
    if (nIdx_start >= (unsigned)numNodes) {
        return;
    }
    const unsigned nIdx_end = min((bid + 1) * BLK_H, (unsigned)numNodes);

    const unsigned eIdx_start = nodePointer[nIdx_start];
    const unsigned eIdx_end = nodePointer[nIdx_end];
    const unsigned num_TC_blocks = blockPartition[bid];
    const unsigned dense_bound = (unsigned)numNodes * (unsigned)embedding_dim;

    __shared__ float sparse_A[BLK_H * BLK_W];
    __shared__ int sparse_AToX_index[BLK_W];
    extern __shared__ float dense_X[];

    constexpr unsigned MAX_TILES_PER_WARP = 4;
    const unsigned tiles_per_pass = blockDim.y * MAX_TILES_PER_WARP;

    for (unsigned pass_base = 0; pass_base < dimTileNum; pass_base += tiles_per_pass) {
        const unsigned pass_tiles = min(tiles_per_pass, dimTileNum - pass_base);

        wmma::fragment<wmma::matrix_a, BLK_H, BLK_H, BLK_W, wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, BLK_H, BLK_H, BLK_W, wmma::precision::tf32, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, BLK_H, BLK_H, BLK_W, float> acc_frag[MAX_TILES_PER_WARP];
        #pragma unroll
        for (unsigned p = 0; p < MAX_TILES_PER_WARP; p++) {
            wmma::fill_fragment(acc_frag[p], 0.0f);
        }

        for (unsigned i = 0; i < num_TC_blocks; i++) {
            if (tid < BLK_W) {
                sparse_AToX_index[tid] = numNodes + 1;
            }
            #pragma unroll
            for (unsigned idx = tid; idx < BLK_W * BLK_H; idx += threadPerBlock) {
                sparse_A[idx] = 0.0f;
            }
            for (unsigned idx = tid; idx < pass_tiles * BLK_W * BLK_H; idx += threadPerBlock) {
                dense_X[idx] = 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (unsigned eIdx = eIdx_start + tid; eIdx < eIdx_end; eIdx += threadPerBlock) {
                unsigned col = edgeToColumn[eIdx];
                if (i * BLK_W <= col && col < (i + 1) * BLK_W) {
                    unsigned row_local = edgeToRow[eIdx] % BLK_H;
                    unsigned col_local = col % BLK_W;
                    sparse_A[row_local * BLK_W + col_local] = 1.0f;
                    sparse_AToX_index[col_local] = edgeList[eIdx];
                }
            }
            __syncthreads();

            #pragma unroll
            for (unsigned p = 0; p < MAX_TILES_PER_WARP; p++) {
                unsigned local_tile = wid + p * blockDim.y;
                unsigned tile = pass_base + local_tile;
                if (local_tile < pass_tiles) {
                    #pragma unroll
                    for (unsigned idx = laneid; idx < BLK_W * BLK_H; idx += warpSize) {
                        unsigned dense_rowIdx = sparse_AToX_index[idx % BLK_W];
                        unsigned dense_dimIdx = idx / BLK_W;
                        unsigned col_dim = tile * BLK_H + dense_dimIdx;
                        unsigned target_idx = local_tile * BLK_W * BLK_H + idx;
                        if (dense_rowIdx >= (unsigned)numNodes || col_dim >= (unsigned)embedding_dim) {
                            dense_X[target_idx] = 0.0f;
                        } else {
                            unsigned source_idx = dense_rowIdx * (unsigned)embedding_dim + col_dim;
                            dense_X[target_idx] = (source_idx < dense_bound) ? input[source_idx] : 0.0f;
                        }
                    }
                }
            }
            __syncthreads();

            wmma::load_matrix_sync(a_frag, sparse_A, BLK_W);
            #pragma unroll
            for (unsigned t = 0; t < a_frag.num_elements; t++) {
                a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
            }

            #pragma unroll
            for (unsigned p = 0; p < MAX_TILES_PER_WARP; p++) {
                unsigned local_tile = wid + p * blockDim.y;
                if (local_tile < pass_tiles) {
                    wmma::load_matrix_sync(b_frag, dense_X + local_tile * BLK_W * BLK_H, BLK_W);
                    #pragma unroll
                    for (unsigned t = 0; t < b_frag.num_elements; t++) {
                        b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
                    }
                    wmma::mma_sync(acc_frag[p], a_frag, b_frag, acc_frag[p]);
                }
            }
            __syncthreads();
        }

        const bool full_rows = (nIdx_start + BLK_H <= (unsigned)numNodes);
        #pragma unroll
        for (unsigned p = 0; p < MAX_TILES_PER_WARP; p++) {
            unsigned local_tile = wid + p * blockDim.y;
            unsigned tile = pass_base + local_tile;
            const bool active = (local_tile < pass_tiles);
            const bool full_cols = active && ((tile + 1) * BLK_H <= (unsigned)embedding_dim);
            if (active && full_rows && full_cols) {
                wmma::store_matrix_sync(
                    output + nIdx_start * embedding_dim + tile * BLK_H,
                    acc_frag[p], embedding_dim, wmma::mem_row_major);
            } else if (active) {
                float* warp_stage = dense_X + wid * BLK_H * BLK_H;
                wmma::store_matrix_sync(warp_stage, acc_frag[p], BLK_H, wmma::mem_row_major);
                __syncwarp();
                const unsigned valid_rows = nIdx_end - nIdx_start;
                const unsigned valid_cols = min((unsigned)BLK_H, (unsigned)embedding_dim - tile * BLK_H);
                for (unsigned idx = laneid; idx < BLK_H * BLK_H; idx += warpSize) {
                    unsigned r = idx / BLK_H;
                    unsigned c = idx % BLK_H;
                    if (r < valid_rows && c < valid_cols) {
                        output[(nIdx_start + r) * embedding_dim + tile * BLK_H + c] = warp_stage[idx];
                    }
                }
                __syncwarp();
            }
            __syncthreads();
        }
    }
}

std::vector<torch::Tensor> spmm_forward_cuda(
    torch::Tensor nodePointer,
    torch::Tensor edgeList,
    torch::Tensor blockPartition,
    torch::Tensor edgeToColumn,
    torch::Tensor edgeToRow,
    int num_nodes,
    int num_edges,
    int embedding_dim,
    torch::Tensor input
) {
    auto output = torch::zeros_like(input);
    const int num_row_windows = blockPartition.size(0);
    const int WARPperBlock = WPB;

    dim3 grid(num_row_windows, 1, 1);
    dim3 block(32, WARPperBlock, 1);

    const int dimTileNum = (embedding_dim + BLK_H - 1) / BLK_H;
    const int passTiles = min(dimTileNum, WARPperBlock * 4);
    const int stageFloats = max(passTiles * BLK_W * BLK_H, WARPperBlock * BLK_H * BLK_H);
    const int dynamic_shared_size = stageFloats * sizeof(float);

    spmm_forward_cuda_kernel<<<grid, block, dynamic_shared_size>>>(
        nodePointer.data_ptr<int>(),
        edgeList.data_ptr<int>(),
        blockPartition.data_ptr<int>(),
        edgeToColumn.data_ptr<int>(),
        edgeToRow.data_ptr<int>(),
        num_nodes, num_edges, embedding_dim,
        input.data_ptr<float>(),
        output.data_ptr<float>()
    );

    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(error));
        exit(-1);
    }

    return {output};
}
