#include "./globals.hpp"
#include <algorithm>
#include <cstdlib>
#include <ctime>
#include <vector>

namespace {

constexpr ull kChunkEdges = 64000000ULL; // 64M edges (~512 MB chunk buffer max)

void fail_and_exit(const string& msg) {
    cerr << "ERROR: " << msg << endl;
    std::exit(1);
}

ull open_edge_file_and_count(const string& input, ifstream& infile) {
    infile.open(input, ios::in | ios::binary);
    if (!infile.is_open()) {
        fail_and_exit("Failed to open input file: " + input);
    }
    infile.seekg(0, std::ios::end);
    std::streampos pos = infile.tellg();
    if (pos < 0) {
        fail_and_exit("Failed to determine size of input file: " + input);
    }
    ull size = static_cast<ull>(pos);
    if (size % sizeof(Edge) != 0) {
        fail_and_exit("Input file size is not a multiple of sizeof(Edge): " + input);
    }
    infile.clear();
    infile.seekg(0);
    return size / sizeof(Edge);
}

void scan_max_nodes(ifstream& infile, ull totalSize, uint partSize, Edge* byteEdges,
                    uint& maxNode, uint& maxSrcNode) {
    maxNode = 0;
    maxSrcNode = 0;
    infile.clear();
    infile.seekg(0);
    ull counter = 0;
    while (counter < totalSize) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges), sizeof(Edge) * readsize);
        if (!infile) {
            fail_and_exit("Short read while scanning edge file");
        }
        for (ull i = 0; i < readsize; ++i) {
            if (maxSrcNode < byteEdges[i].source) maxSrcNode = byteEdges[i].source;
            if (maxNode < byteEdges[i].source) maxNode = byteEdges[i].source;
            if (maxNode < byteEdges[i].end) maxNode = byteEdges[i].end;
        }
        counter += readsize;
    }
}

} // namespace

bool IsWeightedFormat(string format) {
    return (format == "bwcsr") || (format == "wcsr") || (format == "wel");
}

string GetFileExtension(string fileName) {
    if (fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".") + 1);
    return "";
}

void convertTxtToByte(string input) {
    cout << "convertTxtToByte" << endl;
    clock_t startTime = clock();
    ifstream infile(input);
    if (!infile.is_open()) {
        fail_and_exit("Failed to open text edge list: " + input);
    }
    string outPath = (input.length() > 3 ? input.substr(0, input.length() - 3) : input + ".") + "toB";
    std::ofstream outfile(outPath, std::ofstream::binary);
    if (!outfile.is_open()) {
        fail_and_exit("Failed to open output file: " + outPath);
    }

    stringstream ss;
    uint maxNode = 0;
    uint minNode = UINT32_MAX;
    string line;
    vector<Edge> edges;
    edges.reserve(std::min<size_t>(kChunkEdges, 4000000));
    Edge newEdge{};
    ull lineCount = 0;

    while (getline(infile, line)) {
        if (line.empty() || line[0] == '#' || line[0] == '%') continue;
        ss.str("");
        ss.clear();
        ss << line;
        if (!(ss >> newEdge.source >> newEdge.end)) continue;

        lineCount++;
        edges.push_back(newEdge);
        maxNode = std::max(maxNode, std::max(newEdge.source, newEdge.end));
        minNode = std::min(minNode, std::min(newEdge.source, newEdge.end));

        if (edges.size() >= kChunkEdges) {
            outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(Edge) * edges.size());
            edges.clear();
        }
    }
    if (!edges.empty()) {
        outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(Edge) * edges.size());
        edges.clear();
    }

    cout << "max node " << maxNode << endl;
    cout << "min node " << (lineCount > 0 ? minNode : 0) << endl;
    cout << "write " << lineCount << " lines" << endl;

    outfile.close();
    infile.close();
    clock_t endTime = clock();
    cout << setprecision(9) << static_cast<double>(endTime - startTime) / CLOCKS_PER_SEC
         << "s | S0:Prepare [edges] OK" << endl;
}

void convertByteToBCSR(string input) {
    cout << "convertByteToBCSR" << endl;
    clock_t startTime = clock();
    ifstream infile;
    ull totalSize = open_edge_file_and_count(input, infile);
    cout << "total edge Size " << totalSize << endl;

    uint partSize = static_cast<uint>(std::min<ull>(std::max<ull>(totalSize, 1ULL), kChunkEdges));
    std::vector<Edge> byteEdges(partSize);

    uint maxNode = 0, maxSrcNode = 0;
    scan_max_nodes(infile, totalSize, partSize, byteEdges.data(), maxNode, maxSrcNode);
    ull vertexSize = totalSize > 0 ? (static_cast<ull>(maxNode) + 1ULL) : 0ULL;
    cout << "max node is " << maxNode << endl;
    cout << "max source node is " << maxSrcNode << endl;

    std::vector<ull> degree(vertexSize, 0);
    std::vector<ull> nodePointers(vertexSize, 0);
    std::vector<ull> nodePointersAnkor(vertexSize, 0);
    std::vector<OutEdge> edges(totalSize);

    cout << "calculate degree " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            degree[byteEdges[i].source]++;
        }
        counter += readsize;
    }

    ull tempPointer = 0;
    for (ull i = 0; i < vertexSize; i++) {
        nodePointers[i] = tempPointer;
        if (nodePointers[i] > totalSize) {
            fail_and_exit("nodePointers overflow at vertex " + std::to_string(i));
        }
        tempPointer += degree[i];
    }

    cout << "calculate edges " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            uint src = byteEdges[i].source;
            ull location = nodePointers[src] + nodePointersAnkor[src];
            edges[location].end = byteEdges[i].end;
            nodePointersAnkor[src]++;
        }
        counter += readsize;
    }

    for (ull i = 0; i < totalSize; i++) {
        if (edges[i].end > maxNode) {
            fail_and_exit("edge endpoint out of range at index " + std::to_string(i));
        }
    }

    std::ofstream outfile(input.substr(0, input.length() - 3) + "bcsr", std::ofstream::binary);
    if (!outfile.is_open()) fail_and_exit("Failed to open output .bcsr file");
    outfile.write(reinterpret_cast<const char*>(&vertexSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(&totalSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(nodePointers.data()), sizeof(ull) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(OutEdge) * totalSize);
    outfile.close();

    clock_t endTime = clock();
    cout << setprecision(9) << static_cast<double>(endTime - startTime) / CLOCKS_PER_SEC
         << "s | S0:Prepare [edges] OK" << endl;
}

void convertByteToBCSC(string input) {
    cout << "convertByteToBCSC" << endl;
    clock_t startTime = clock();
    ifstream infile;
    ull totalSize = open_edge_file_and_count(input, infile);
    cout << "total edge Size " << totalSize << endl;

    uint partSize = static_cast<uint>(std::min<ull>(std::max<ull>(totalSize, 1ULL), kChunkEdges));
    std::vector<Edge> byteEdges(partSize);

    uint maxNode = 0, maxSrcNode = 0;
    scan_max_nodes(infile, totalSize, partSize, byteEdges.data(), maxNode, maxSrcNode);
    ull vertexSize = totalSize > 0 ? (static_cast<ull>(maxNode) + 1ULL) : 0ULL;
    cout << "max node is " << maxNode << endl;

    std::vector<uint> degree(vertexSize, 0);
    std::vector<uint> inDegree(vertexSize, 0);
    std::vector<ull> nodePointers(vertexSize, 0);
    std::vector<ull> nodePointersAnkor(vertexSize, 0);
    std::vector<OutEdge> edges(totalSize);

    cout << "calculate degree " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            degree[byteEdges[i].source]++;
            inDegree[byteEdges[i].end]++;
        }
        counter += readsize;
    }

    ull tempPointer = 0;
    for (ull i = 0; i < vertexSize; i++) {
        nodePointers[i] = tempPointer;
        if (nodePointers[i] > totalSize) {
            fail_and_exit("nodePointers overflow at vertex " + std::to_string(i));
        }
        tempPointer += inDegree[i];
    }
    cout << "finish calculate nodePointers " << endl;

    cout << "calculate edges " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            uint dst = byteEdges[i].end;
            ull location = nodePointers[dst] + nodePointersAnkor[dst];
            edges[location].end = byteEdges[i].source;
            nodePointersAnkor[dst]++;
        }
        counter += readsize;
    }

    for (ull i = 0; i < totalSize; i++) {
        if (edges[i].end >= vertexSize) {
            fail_and_exit("CSC edge source out of range at index " + std::to_string(i));
        }
    }

    std::ofstream outfile(input.substr(0, input.length() - 3) + "bcsc", std::ofstream::binary);
    if (!outfile.is_open()) fail_and_exit("Failed to open output .bcsc file");
    outfile.write(reinterpret_cast<const char*>(&vertexSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(&totalSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(degree.data()), sizeof(uint) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(nodePointers.data()), sizeof(ull) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(OutEdge) * totalSize);
    outfile.close();

    clock_t endTime = clock();
    cout << setprecision(9) << static_cast<double>(endTime - startTime) / CLOCKS_PER_SEC
         << "s | S0:Prepare [edges] OK" << endl;
}

void convertByteTollBCSC(string input) {
    cout << "convertByteTollBCSC" << endl;
    clock_t startTime = clock();
    ifstream infile;
    ull totalSize = open_edge_file_and_count(input, infile);
    cout << "total edge Size " << totalSize << endl;

    uint partSize = static_cast<uint>(std::min<ull>(std::max<ull>(totalSize, 1ULL), kChunkEdges));
    std::vector<Edge> byteEdges(partSize);

    uint maxNode = 0, maxSrcNode = 0;
    scan_max_nodes(infile, totalSize, partSize, byteEdges.data(), maxNode, maxSrcNode);
    ull vertexSize = totalSize > 0 ? (static_cast<ull>(maxNode) + 1ULL) : 0ULL;
    cout << "max node is " << maxNode << endl;

    std::vector<uint> degree(vertexSize, 0);
    std::vector<uint> inDegree(vertexSize, 0);
    std::vector<ull> nodePointers(vertexSize, 0);
    std::vector<ull> nodePointersAnkor(vertexSize, 0);
    std::vector<llOutEdge> edges(totalSize);

    cout << "calculate degree " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            degree[byteEdges[i].source]++;
            inDegree[byteEdges[i].end]++;
        }
        counter += readsize;
    }

    ull tempPointer = 0;
    for (ull i = 0; i < vertexSize; i++) {
        nodePointers[i] = tempPointer;
        if (nodePointers[i] > totalSize) {
            fail_and_exit("nodePointers overflow at vertex " + std::to_string(i));
        }
        tempPointer += inDegree[i];
    }
    cout << "finish calculate nodePointers " << endl;

    cout << "calculate edges " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            uint dst = byteEdges[i].end;
            ull location = nodePointers[dst] + nodePointersAnkor[dst];
            edges[location].end = static_cast<ull>(byteEdges[i].source);
            nodePointersAnkor[dst]++;
        }
        counter += readsize;
    }

    for (ull i = 0; i < totalSize; i++) {
        if (edges[i].end >= vertexSize) {
            fail_and_exit("llBCSC edge source out of range at index " + std::to_string(i));
        }
    }

    std::ofstream outfile(input.substr(0, input.length() - 3) + "llbcsc", std::ofstream::binary);
    if (!outfile.is_open()) fail_and_exit("Failed to open output .llbcsc file");
    outfile.write(reinterpret_cast<const char*>(&vertexSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(&totalSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(degree.data()), sizeof(uint) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(nodePointers.data()), sizeof(ull) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(llOutEdge) * totalSize);
    outfile.close();

    clock_t endTime = clock();
    cout << setprecision(9) << static_cast<double>(endTime - startTime) / CLOCKS_PER_SEC
         << "s | S0:Prepare [edges] OK" << endl;
}

void convertByteToBWCSR(string input) {
    cout << "convertByteToBWCSR" << endl;
    srand(0);
    clock_t startTime = clock();
    ifstream infile;
    ull totalSize = open_edge_file_and_count(input, infile);
    cout << "total edge Size " << totalSize << endl;

    uint partSize = static_cast<uint>(std::min<ull>(std::max<ull>(totalSize, 1ULL), kChunkEdges));
    std::vector<Edge> byteEdges(partSize);

    uint maxNode = 0, maxSrcNode = 0;
    scan_max_nodes(infile, totalSize, partSize, byteEdges.data(), maxNode, maxSrcNode);
    ull vertexSize = totalSize > 0 ? (static_cast<ull>(maxNode) + 1ULL) : 0ULL;
    cout << "max node is " << maxNode << endl;

    std::vector<ull> degree(vertexSize, 0);
    std::vector<ull> nodePointers(vertexSize, 0);
    std::vector<ull> nodePointersAnkor(vertexSize, 0);
    std::vector<OutEdgeWeighted> edges(totalSize);

    cout << "calculate degree " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            degree[byteEdges[i].source]++;
        }
        counter += readsize;
    }

    ull tempPointer = 0;
    for (ull i = 0; i < vertexSize; i++) {
        nodePointers[i] = tempPointer;
        if (nodePointers[i] > totalSize) {
            fail_and_exit("nodePointers overflow at vertex " + std::to_string(i));
        }
        tempPointer += degree[i];
    }

    cout << "calculate edges " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            uint src = byteEdges[i].source;
            ull location = nodePointers[src] + nodePointersAnkor[src];
            edges[location].end = byteEdges[i].end;
            nodePointersAnkor[src]++;
            edges[location].w8 = rand() % 20;
        }
        counter += readsize;
    }

    for (ull i = 0; i < totalSize; i++) {
        if (edges[i].end >= vertexSize) {
            fail_and_exit("BWCSR edge endpoint out of range at index " + std::to_string(i));
        }
    }

    if (vertexSize > 0) cout << "degree[0] " << degree[0] << endl;
    if (vertexSize > 1) cout << "degree[1] " << degree[1] << endl;

    std::ofstream outfile(input.substr(0, input.length() - 3) + "bwcsr", std::ofstream::binary);
    if (!outfile.is_open()) fail_and_exit("Failed to open output .bwcsr file");
    outfile.write(reinterpret_cast<const char*>(&vertexSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(&totalSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(nodePointers.data()), sizeof(ull) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(OutEdgeWeighted) * totalSize);
    outfile.close();

    clock_t endTime = clock();
    cout << setprecision(9) << static_cast<double>(endTime - startTime) / CLOCKS_PER_SEC
         << "s | S0:Prepare [edges] OK" << endl;
}

void convertByteTollBCSR(string input) {
    cout << "convertByteTollBCSR" << endl;
    clock_t startTime = clock();
    ifstream infile;
    ull totalSize = open_edge_file_and_count(input, infile);
    cout << "total edge Size " << totalSize << endl;

    uint partSize = static_cast<uint>(std::min<ull>(std::max<ull>(totalSize, 1ULL), kChunkEdges));
    std::vector<Edge> byteEdges(partSize);

    uint maxNode = 0, maxSrcNode = 0;
    scan_max_nodes(infile, totalSize, partSize, byteEdges.data(), maxNode, maxSrcNode);
    ull vertexSize = totalSize > 0 ? (static_cast<ull>(maxNode) + 1ULL) : 0ULL;
    cout << "max node is " << maxNode << endl;
    cout << "max source node is " << maxSrcNode << endl;

    std::vector<ull> degree(vertexSize, 0);
    std::vector<ull> nodePointers(vertexSize, 0);
    std::vector<ull> nodePointersAnkor(vertexSize, 0);
    std::vector<ull> edges(totalSize);

    cout << "calculate degree " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            degree[byteEdges[i].source]++;
        }
        counter += readsize;
    }

    ull tempPointer = 0;
    for (ull i = 0; i < vertexSize; i++) {
        nodePointers[i] = tempPointer;
        if (nodePointers[i] > totalSize) {
            fail_and_exit("nodePointers overflow at vertex " + std::to_string(i));
        }
        tempPointer += degree[i];
    }

    cout << "calculate edges " << endl;
    infile.clear();
    infile.seekg(0);
    for (ull counter = 0; counter < totalSize; ) {
        ull readsize = std::min<ull>(partSize, totalSize - counter);
        infile.read(reinterpret_cast<char*>(byteEdges.data()), sizeof(Edge) * readsize);
        for (ull i = 0; i < readsize; ++i) {
            uint src = byteEdges[i].source;
            ull location = nodePointers[src] + nodePointersAnkor[src];
            edges[location] = static_cast<ull>(byteEdges[i].end);
            nodePointersAnkor[src]++;
        }
        counter += readsize;
    }

    for (ull i = 0; i < totalSize; i++) {
        if (edges[i] > maxNode) {
            fail_and_exit("llBCSR edge endpoint out of range at index " + std::to_string(i));
        }
    }

    std::ofstream outfile(input.substr(0, input.length() - 3) + "llbcsr", std::ofstream::binary);
    if (!outfile.is_open()) fail_and_exit("Failed to open output .llbcsr file");
    outfile.write(reinterpret_cast<const char*>(&vertexSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(&totalSize), sizeof(ull));
    outfile.write(reinterpret_cast<const char*>(nodePointers.data()), sizeof(ull) * vertexSize);
    outfile.write(reinterpret_cast<const char*>(edges.data()), sizeof(ull) * totalSize);
    outfile.close();

    clock_t endTime = clock();
    cout << setprecision(9) << static_cast<double>(endTime - startTime) / CLOCKS_PER_SEC
         << "s | S0:Prepare [edges] OK" << endl;
}

void convertToBEL(string input) {
    cout << "convert to BEL" << endl;
    string fileName = input;
    if (GetFileExtension(input) != "bwcsr") {
        fileName = input + ".bwcsr";
    }
    ifstream infile(fileName, ios::in | ios::binary);
    if (!infile.is_open()) {
        fail_and_exit("Failed to open BWCSR file: " + fileName);
    }
    ull vertexArrSize = 0;
    ull edgeArrSize = 0;
    infile.read(reinterpret_cast<char*>(&vertexArrSize), sizeof(ull));
    infile.read(reinterpret_cast<char*>(&edgeArrSize), sizeof(ull));
    cout << "vertex num: " << vertexArrSize << " edge num: " << edgeArrSize << endl;

    std::vector<ull> nodePointers(vertexArrSize);
    std::vector<OutEdgeWeighted> edges(edgeArrSize);
    infile.read(reinterpret_cast<char*>(nodePointers.data()), sizeof(ull) * vertexArrSize);
    infile.read(reinterpret_cast<char*>(edges.data()), sizeof(OutEdgeWeighted) * edgeArrSize);

    std::vector<ull> beldst(edgeArrSize);
    std::vector<uint> belval(edgeArrSize);
    for (ull i = 0; i < edgeArrSize; i++) {
        beldst[i] = static_cast<ull>(edges[i].end);
        belval[i] = edges[i].w8;
    }

    std::ofstream coloutfile(input + ".bel.col", std::ofstream::binary);
    std::ofstream dstoutfile(input + ".bel.dst", std::ofstream::binary);
    std::ofstream valoutfile(input + ".bel.val", std::ofstream::binary);
    ull placeholder = 0;
    coloutfile.write(reinterpret_cast<const char*>(&vertexArrSize), sizeof(ull));
    coloutfile.write(reinterpret_cast<const char*>(&placeholder), sizeof(ull));
    coloutfile.write(reinterpret_cast<const char*>(nodePointers.data()), sizeof(ull) * vertexArrSize);
    coloutfile.close();
    dstoutfile.write(reinterpret_cast<const char*>(&edgeArrSize), sizeof(ull));
    dstoutfile.write(reinterpret_cast<const char*>(&placeholder), sizeof(ull));
    dstoutfile.write(reinterpret_cast<const char*>(beldst.data()), sizeof(ull) * edgeArrSize);
    dstoutfile.close();
    valoutfile.write(reinterpret_cast<const char*>(&edgeArrSize), sizeof(ull));
    valoutfile.write(reinterpret_cast<const char*>(&placeholder), sizeof(ull));
    valoutfile.write(reinterpret_cast<const char*>(belval.data()), sizeof(uint) * edgeArrSize);
    valoutfile.close();
    cout << "BEL OK" << endl;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cout << "Usage: converter <mode> <input_file>\n";
        cout << "Modes:\n";
        cout << "  txt2byte    - Convert text edge list to binary (.toB)\n";
        cout << "  byte2bcsr   - Convert binary to BCSR (.bcsr)\n";
        cout << "  byte2bcsc   - Convert binary to BCSC (.bcsc)\n";
        cout << "  byte2bwcsr  - Convert binary to weighted BCSR (.bwcsr)\n";
        cout << "  byte2llbcsr - Convert binary to large BCSR (.llbcsr)\n";
        cout << "  byte2llbcsc - Convert binary to large BCSC (.llbcsc)\n";
        cout << "  toBEL       - Convert BWCSR to BEL format\n";
        return 1;
    }

    string mode = string(argv[1]);
    string input = string(argv[2]);
    if (mode == "txt2byte") convertTxtToByte(input);
    else if (mode == "byte2bcsr") convertByteToBCSR(input);
    else if (mode == "byte2bcsc") convertByteToBCSC(input);
    else if (mode == "byte2bwcsr") convertByteToBWCSR(input);
    else if (mode == "byte2llbcsr") convertByteTollBCSR(input);
    else if (mode == "byte2llbcsc") convertByteTollBCSC(input);
    else if (mode == "toBEL") convertToBEL(input);
    else {
        cerr << "Unknown mode: " << mode << endl;
        return 1;
    }
    return 0;
}
