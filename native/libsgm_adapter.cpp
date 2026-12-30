// Small C ABI for the optional, separately built libSGM backend.
#include "libsgm.h"
#include <cstdint>

extern "C" {
int vision_sgm_abi() { return 1; }

void* vision_sgm_create(int width, int height, int disparities, int paths,
                        int p1, int p2, float uniqueness, int lr_diff) noexcept {
    try {
        auto path = paths == 8 ? sgm::PathType::SCAN_8PATH : sgm::PathType::SCAN_4PATH;
        const sgm::StereoSGM::Parameters params(p1, p2, uniqueness, true, path, 0, lr_diff);
        return new sgm::StereoSGM(width, height, disparities, 8, 16,
                                  sgm::EXECUTE_INOUT_HOST2HOST, params);
    } catch (...) {
        return nullptr;
    }
}

int vision_sgm_compute(void* handle, const uint8_t* left, const uint8_t* right,
                       uint16_t* output) noexcept {
    try {
        static_cast<sgm::StereoSGM*>(handle)->execute(left, right, output);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vision_sgm_invalid(void* handle) {
    return static_cast<sgm::StereoSGM*>(handle)->get_invalid_disparity();
}

void vision_sgm_destroy(void* handle) {
    delete static_cast<sgm::StereoSGM*>(handle);
}
}
