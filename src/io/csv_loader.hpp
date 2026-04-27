#pragma once
// csv_loader.hpp - Load a CSV file into an InMemoryTable
//
// Design:
//   - All column values are int64_t (SQL integer type)
//   - String columns are interned: FNV-1a hash of the string value
//   - Header row determines column names
//   - Blank cells and non-numeric values use the string intern table
//   - Returns the loaded table + a string dictionary for display

#include "../operators/scan_translator.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdint>
#include <algorithm>
#include <cctype>
#include <cstring>

// FNV-1a 64-bit hash over a raw byte range
static inline uint64_t fnv1a_hash64(const char* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<unsigned char>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}
static inline uint64_t fnv1a_hash64(const std::string& s) {
    return fnv1a_hash64(s.data(), s.size());
}

// String interning dictionary: string → FNV-1a hash (stable across loads)
struct StringDict {
    std::unordered_map<std::string, int64_t> strToId;
    std::unordered_map<int64_t, std::string> idToStr;

    int64_t intern(const std::string& s) {
        auto it = strToId.find(s);
        if (it != strToId.end()) return it->second;
        int64_t h = static_cast<int64_t>(fnv1a_hash64(s));
        strToId[s] = h;
        idToStr[h] = s;
        return h;
    }

    // Intern from a raw char range — avoids heap allocation for repeated strings.
    int64_t internRaw(const char* data, size_t len) {
        int64_t h = static_cast<int64_t>(fnv1a_hash64(data, len));
        if (idToStr.count(h)) return h;   // already known — no string construction
        std::string s(data, len);
        strToId[s] = h;
        idToStr[h] = std::move(s);
        return h;
    }

    const std::string& lookup(int64_t id) const {
        static const std::string empty = "(null)";
        auto it = idToStr.find(id);
        return it != idToStr.end() ? it->second : empty;
    }
};

// Result of loading a CSV
struct CSVTable {
    InMemoryTable  table;
    StringDict     strings;       // per-table string dictionary
    // Which columns are string (non-numeric) type
    std::vector<bool> isStringCol;

    CSVTable() = default;

    // Custom copy/move constructors: table.strings is a raw pointer into
    // strings.idToStr, so it must be re-pointed after any copy or move.
    CSVTable(const CSVTable& o)
        : table(o.table), strings(o.strings), isStringCol(o.isStringCol) {
        table.strings = &strings.idToStr;
    }
    CSVTable(CSVTable&& o) noexcept
        : table(std::move(o.table)), strings(std::move(o.strings)),
          isStringCol(std::move(o.isStringCol)) {
        table.strings = &strings.idToStr;
    }
    CSVTable& operator=(const CSVTable& o) {
        if (this != &o) {
            table = o.table; strings = o.strings; isStringCol = o.isStringCol;
            table.strings = &strings.idToStr;
        }
        return *this;
    }
    CSVTable& operator=(CSVTable&& o) noexcept {
        if (this != &o) {
            table = std::move(o.table); strings = std::move(o.strings);
            isStringCol = std::move(o.isStringCol);
            table.strings = &strings.idToStr;
        }
        return *this;
    }
};

// Trim whitespace from both ends
static inline std::string csvTrim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n\"");
    if (a == std::string::npos) return {};
    size_t b = s.find_last_not_of(" \t\r\n\"");
    return s.substr(a, b - a + 1);
}

// Parse one CSV line into fields, handling quoted fields with commas.
static inline std::vector<std::string> csvSplitLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool inQuote = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '"') {
            if (inQuote && i + 1 < line.size() && line[i + 1] == '"') {
                cur += '"'; ++i;  // escaped quote
            } else {
                inQuote = !inQuote;
            }
        } else if (c == ',' && !inQuote) {
            fields.push_back(csvTrim(cur));
            cur.clear();
        } else {
            cur += c;
        }
    }
    fields.push_back(csvTrim(cur));
    return fields;
}

// Try to parse a string as int64_t. Returns true on success.
static inline bool tryParseInt(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    size_t start = (s[0] == '-' || s[0] == '+') ? 1 : 0;
    if (start == s.size()) return false;
    for (size_t i = start; i < s.size(); ++i)
        if (!std::isdigit((unsigned char)s[i])) return false;
    try {
        out = std::stoll(s);
        return true;
    } catch (...) {
        return false;
    }
}

// Try to parse a string as a decimal (must have a '.' and digits only).
// Returns true only for values like "15.23", not integers like "24".
static inline bool tryParseDouble(const std::string& s, double& out) {
    if (s.empty()) return false;
    bool hasDigit = false, hasDot = false;
    size_t start = (s[0] == '-' || s[0] == '+') ? 1 : 0;
    for (size_t i = start; i < s.size(); ++i) {
        if (std::isdigit((unsigned char)s[i])) { hasDigit = true; }
        else if (s[i] == '.' && !hasDot) { hasDot = true; }
        else return false;
    }
    if (!hasDigit || !hasDot) return false;
    try { out = std::stod(s); return true; } catch (...) { return false; }
}

// Check if string matches date format YYYY-MM-DD
static inline bool isDateStr(const std::string& s) {
    if (s.size() != 10) return false;
    for (int i : {0, 1, 2, 3, 5, 6, 8, 9})
        if (!std::isdigit((unsigned char)s[i])) return false;
    return s[4] == '-' && s[7] == '-';
}

// Convert "YYYY-MM-DD" → YYYYMMDD integer
static inline int64_t parseDateInt(const std::string& s) {
    int y = std::stoi(s.substr(0, 4));
    int m = std::stoi(s.substr(5, 2));
    int d = std::stoi(s.substr(8, 2));
    return y * 10000 + m * 100 + d;
}

// Split a pipe-delimited line, stripping the trailing empty field from trailing '|'
static inline std::vector<std::string> pipeSplitLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    for (char c : line) {
        if (c == '|') {
            fields.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    // Don't push the trailing empty field after final '|'
    if (!cur.empty()) fields.push_back(cur);
    return fields;
}

// Load a CSV file. The first row must be a header.
// tableName: the SQL table name to use.
// Returns a CSVTable with the loaded data.
inline CSVTable loadCSV(const std::string& path, const std::string& tableName) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open CSV file: " + path);

    CSVTable result;
    InMemoryTable& tbl = result.table;
    tbl.name    = tableName;
    tbl.numRows = 0;

    std::string line;

    // ── Header row ────────────────────────────────────────────────────────────
    if (!std::getline(file, line))
        throw std::runtime_error("CSV file is empty: " + path);

    // Strip BOM if present
    if (line.size() >= 3 &&
        (unsigned char)line[0] == 0xEF &&
        (unsigned char)line[1] == 0xBB &&
        (unsigned char)line[2] == 0xBF)
        line = line.substr(3);

    std::vector<std::string> headers = csvSplitLine(line);
    size_t numCols = headers.size();
    if (numCols == 0)
        throw std::runtime_error("CSV has no columns: " + path);

    tbl.columnNames = headers;
    tbl.columns.resize(numCols);
    result.isStringCol.resize(numCols, false);

    // ── Data rows — two-pass ──────────────────────────────────────────────────
    // Pass 1: detect column types by scanning the first 200 rows.
    // If any value in a column is non-numeric, it's a string column.
    std::vector<std::vector<std::string>> rawRows;
    rawRows.reserve(4096);

    size_t typeCheckRows = 0;
    std::vector<bool> sawNonInt(numCols, false);
    std::vector<bool> sawDecimal(numCols, false);

    while (std::getline(file, line)) {
        if (line.empty() || line == "\r") continue;
        auto fields = csvSplitLine(line);
        // Pad or truncate to numCols
        fields.resize(numCols);
        rawRows.push_back(std::move(fields));

        if (typeCheckRows < 200) {
            for (size_t c = 0; c < numCols; ++c) {
                const std::string& cell = rawRows.back()[c];
                if (cell.empty()) continue;
                int64_t dummy; double ddummy;
                if (tryParseDouble(cell, ddummy)) {
                    sawDecimal[c] = true;
                } else if (!tryParseInt(cell, dummy)) {
                    sawNonInt[c] = true;
                }
            }
            ++typeCheckRows;
        }
    }

    // Assign column types
    for (size_t c = 0; c < numCols; ++c) {
        result.isStringCol[c] = sawNonInt[c];
        if (sawNonInt[c]) {
            tbl.columnTypes.push_back(SQLType::Varchar);
        } else if (sawDecimal[c]) {
            tbl.columnTypes.push_back(SQLType::Double);
        } else {
            tbl.columnTypes.push_back(SQLType::Integer);
        }
    }

    // Pass 2: fill columns
    tbl.numRows = rawRows.size();
    for (size_t c = 0; c < numCols; ++c)
        tbl.columns[c].resize(tbl.numRows, 0);

    for (size_t row = 0; row < rawRows.size(); ++row) {
        for (size_t c = 0; c < numCols; ++c) {
            const std::string& cell = rawRows[row][c];
            if (result.isStringCol[c]) {
                tbl.columns[c][row] = cell.empty() ? 0 : result.strings.intern(cell);
            } else if (tbl.columnTypes[c] == SQLType::Double) {
                double d = 0.0;
                tryParseDouble(cell, d);
                int64_t bits;
                std::memcpy(&bits, &d, sizeof(bits));
                tbl.columns[c][row] = bits;
            } else {
                int64_t v = 0;
                tryParseInt(cell, v);
                tbl.columns[c][row] = v;
            }
        }
    }

    // Wire the string dictionary so the planner can do LIKE matching at plan time
    result.table.strings = &result.strings.idToStr;
    return result;
}

// Load a TPC-H .tbl file (pipe-delimited, no header, trailing '|' on each line).
// colNames: explicit column names for the schema.
// Dates (YYYY-MM-DD) are converted to integer YYYYMMDD.
// Single-pass design: reads a 200-row sample for type detection, then fills
// columns directly without materialising all rows in memory.
inline CSVTable loadTBL(const std::string& path, const std::string& tableName,
                         const std::vector<std::string>& colNames) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open TBL file: " + path);

    // Snapshot file size for row-count estimation later
    file.seekg(0, std::ios::end);
    auto fileSize = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);

    CSVTable result;
    InMemoryTable& tbl = result.table;
    tbl.name    = tableName;
    tbl.numRows = 0;

    size_t numCols = colNames.size();
    tbl.columnNames = colNames;
    tbl.columns.resize(numCols);
    result.isStringCol.resize(numCols, false);

    std::vector<bool> sawNonInt(numCols, false);
    std::vector<bool> sawDecimal(numCols, false);
    std::vector<bool> sawDate(numCols, false);

    // ── Phase 1: read up to 200 rows as a type-detection sample ──────────────
    std::vector<std::vector<std::string>> sample;
    sample.reserve(200);
    std::string line;

    while (sample.size() < 200 && std::getline(file, line)) {
        if (line.empty() || line == "\r") continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto fields = pipeSplitLine(line);
        fields.resize(numCols);
        for (size_t c = 0; c < numCols; ++c) {
            const std::string& cell = fields[c];
            if (cell.empty()) continue;
            double ddummy; int64_t dummy;
            if (isDateStr(cell))                  sawDate[c]    = true;
            else if (tryParseDouble(cell, ddummy)) sawDecimal[c] = true;
            else if (!tryParseInt(cell, dummy))    sawNonInt[c]  = true;
        }
        sample.push_back(std::move(fields));
    }

    // ── Determine final column kinds ──────────────────────────────────────────
    enum class ColKind : uint8_t { Int, Double, Date, Str };
    std::vector<ColKind> colKind(numCols);
    for (size_t c = 0; c < numCols; ++c) {
        if (sawDate[c]) {
            colKind[c] = ColKind::Date;
            tbl.columnTypes.push_back(SQLType::Integer);
        } else if (sawNonInt[c]) {
            colKind[c] = ColKind::Str;
            result.isStringCol[c] = true;
            tbl.columnTypes.push_back(SQLType::Varchar);
        } else if (sawDecimal[c]) {
            colKind[c] = ColKind::Double;
            tbl.columnTypes.push_back(SQLType::Double);
        } else {
            colKind[c] = ColKind::Int;
            tbl.columnTypes.push_back(SQLType::Integer);
        }
    }

    // Estimate total row count from file size and bytes consumed by the sample
    size_t estimatedRows = 65536;
    if (!sample.empty()) {
        auto sampleEndPos = static_cast<size_t>(file.tellg());
        size_t avgBytesPerRow = sampleEndPos / sample.size();
        if (avgBytesPerRow > 0)
            estimatedRows = fileSize / avgBytesPerRow + sample.size();
    }
    for (size_t c = 0; c < numCols; ++c)
        tbl.columns[c].reserve(estimatedRows);

    // ── Parse one field from a raw char range and push into column c ─────────
    auto pushField = [&](size_t c, const char* fs, const char* fe) {
        int64_t v = 0;
        size_t flen = static_cast<size_t>(fe - fs);
        switch (colKind[c]) {
            case ColKind::Date:
                if (flen == 10) {
                    int y = (fs[0]-'0')*1000+(fs[1]-'0')*100+(fs[2]-'0')*10+(fs[3]-'0');
                    int m = (fs[5]-'0')*10+(fs[6]-'0');
                    int d = (fs[8]-'0')*10+(fs[9]-'0');
                    v = int64_t(y)*10000 + m*100 + d;
                }
                break;
            case ColKind::Int: {
                bool neg = flen > 0 && fs[0] == '-';
                int64_t n = 0;
                for (const char* p = fs + (neg ? 1 : 0); p < fe; ++p)
                    n = n*10 + (*p - '0');
                v = neg ? -n : n;
                break;
            }
            case ColKind::Double: {
                // strtod needs NUL-termination; copy to a small stack buffer
                char buf[32]; size_t n = std::min(flen, sizeof(buf)-1);
                std::memcpy(buf, fs, n); buf[n] = '\0';
                double d = std::strtod(buf, nullptr);
                std::memcpy(&v, &d, 8);
                break;
            }
            case ColKind::Str:
                if (flen > 0) v = result.strings.internRaw(fs, flen);
                break;
        }
        tbl.columns[c].push_back(v);
    };

    // Fill one line: scan for '|' delimiters without allocating a vector<string>
    auto parseLine = [&](const std::string& ln) {
        const char* ptr = ln.data();
        const char* end = ptr + ln.size();
        for (size_t c = 0; c < numCols; ++c) {
            const char* fieldStart = ptr;
            while (ptr < end && *ptr != '|') ++ptr;
            pushField(c, fieldStart, ptr);
            if (ptr < end) ++ptr;  // skip '|'
        }
    };

    // ── Phase 2: fill sample rows, then stream remaining rows directly ────────
    for (auto& fields : sample) {
        // Sample rows are already split; re-use the fast per-field push path
        for (size_t c = 0; c < numCols; ++c)
            pushField(c, fields[c].data(), fields[c].data() + fields[c].size());
    }
    sample.clear();   // release the 200-row buffer before the main read loop

    while (std::getline(file, line)) {
        if (line.empty() || line == "\r") continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        parseLine(line);
    }

    tbl.numRows = tbl.columns.empty() ? 0 : tbl.columns[0].size();

    // Wire the string dictionary for LIKE plan-time evaluation
    result.table.strings = &result.strings.idToStr;
    return result;
}

