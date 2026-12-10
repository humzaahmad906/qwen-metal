/*
 * quant_loader.cpp — MLX checkpoint detection helper.
 * Full conversion is handled by scripts/convert_mlx_q8.py.
 */
#include "quant_loader.h"
#include "safetensors.h"

#include <cstdio>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace qie {

bool is_mlx_q8_checkpoint(const std::string& dir) {
    // Look for any *.safetensors file in dir and check the first tensor key.
    fs::path d(dir);
    std::string shard_path;
    try {
        for (auto& e : fs::directory_iterator(d)) {
            if (e.path().extension() == ".safetensors") {
                shard_path = e.path().string();
                break;
            }
        }
    } catch (const std::exception&) {
        return false;
    }
    if (shard_path.empty()) return false;

    std::string err;
    auto st = QIESafeTensors::open(shard_path, err, /*device=*/nullptr);
    if (!st) return false;

    for (auto& ti : st->tensors()) {
        if (ti.name.rfind("language_model.model.", 0) == 0)
            return true;
        if (ti.name.rfind("model.language_model.", 0) == 0)
            return false;
    }
    return false;
}

}  // namespace qie
