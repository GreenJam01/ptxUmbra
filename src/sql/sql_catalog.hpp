#pragma once
// sql_catalog.hpp - Table registry
//
// Maps table names to InMemoryTable pointers.
// The planner uses this to resolve FROM clauses.

#include "../operators/scan_translator.hpp"
#include <string>
#include <unordered_map>
#include <stdexcept>

// FNV-1a 64-bit (same as used in scan_translator / csv_table)
inline int64_t catalogFnv1a(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return static_cast<int64_t>(h);
}

class SQLCatalog {
    std::unordered_map<std::string, const InMemoryTable*> tables;
    // Interned runtime strings (e.g. results of SUBSTRING at plan time)
    std::unordered_map<int64_t, std::string> runtimeStrings;


public:
    const std::unordered_map<int64_t, std::string>& getRuntimeStrings() const {
        return runtimeStrings;
    }

    void registerTable(const InMemoryTable* tbl) {
        tables[tbl->name] = tbl;
    }

    void unregisterTable(const std::string& name) {
        tables.erase(name);
    }

    const InMemoryTable* lookup(const std::string& name) const {
        auto it = tables.find(name);
        if (it == tables.end())
            throw std::runtime_error("Unknown table: " + name);
        return it->second;
    }

    bool has(const std::string& name) const {
        return tables.count(name) > 0;
    }

    // Intern a runtime string and return its hash (FNV-1a).
    // Used by SUBSTRING and similar functions that produce new string values.
    int64_t internString(const std::string& s) {
        int64_t h = catalogFnv1a(s);
        runtimeStrings[h] = s;
        return h;
    }

    // Look up a string value by its hash — checks runtime strings first,
    // then all registered table dictionaries. Used for ORDER BY / SUBSTRING.
    std::string lookupString(int64_t hash) const {
        auto rit = runtimeStrings.find(hash);
        if (rit != runtimeStrings.end()) return rit->second;
        for (auto& [name, tbl] : tables) {
            if (!tbl->strings) continue;
            auto it = tbl->strings->find(hash);
            if (it != tbl->strings->end()) return it->second;
        }
        return {};
    }
};
