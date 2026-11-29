// studio_gen.cpp — JNI bridge for Studio on-device SD 1.5 image generation.
// Engine: upstream leejet/stable-diffusion.cpp (public, CPU-only build).
// NO other app's code is used here. Video (LTX) is NOT wired: upstream only
// supports LTX-2.3/2.5, which need a 12B Gemma text encoder — not viable
// on-device in this build. Images (SD 1.5, one checkpoint file) are viable.
#include <jni.h>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include "stable-diffusion.h"

namespace {

// 0=idle 1=generating 2=done 3=error 4=cancelled
static std::atomic<int> g_state{0};
static std::atomic<int> g_pct{0};
static std::string g_error;
static std::string g_out;
static std::mutex g_mu;
static sd_ctx_t* g_ctx = nullptr;
static std::string g_ctxModel;
static std::atomic<bool> g_cancelReq{false};

static void setError(const std::string& e) {
    std::lock_guard<std::mutex> l(g_mu);
    g_error = e;
}
static std::string getError() {
    std::lock_guard<std::mutex> l(g_mu);
    return g_error;
}

static void progressCb(const sd_generation_progress_t* p, void* /*data*/) {
    if (!p || p->total <= 0) return;
    int pct = (int)((p->completed * 100) / p->total);
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    g_pct.store(pct);
}

static bool fileExists(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

static bool ensureCtx(const std::string& modelPath, std::string& err) {
    if (g_ctx && g_ctxModel == modelPath) return true;
    if (g_ctx) {
        sd_ctx_free(g_ctx);
        g_ctx = nullptr;
    }
    sd_ctx_opt_t* opt = sd_ctx_opt_create();
    if (!opt) { err = "no-memory"; return false; }
    bool ok = true;
    if (sd_opt_set_string(opt, "model_path", modelPath.c_str()) != SD_STATUS_OK) ok = false;
    if (ok && sd_opt_set_int(opt, "n_threads", 8) != SD_STATUS_OK) ok = false;
    if (ok && sd_ctx_create(opt, &g_ctx) != SD_STATUS_OK) {
        const char* e = sd_get_last_error();
        err = e && *e ? e : "ctx-create-failed";
        ok = false;
    }
    sd_opt_free(opt);
    if (!ok) return false;
    if (!sd_ctx_supports_image_generation(g_ctx)) {
        sd_ctx_free(g_ctx);
        g_ctx = nullptr;
        err = "model-no-image";
        return false;
    }
    g_ctxModel = modelPath;
    sd_set_generation_progress_callback(g_ctx, progressCb, nullptr);
    return true;
}

// Write U8 RGB [3,W,H] as a 24-bit BMP (BGR, bottom-up). Android BitmapFactory
// decodes BMP, and the Java side converts it to PNG for the scene.
static bool writeBmp(const char* path, const uint8_t* rgb, int w, int h) {
    int rowSize = ((w * 3 + 3) / 4) * 4;
    int imgSize = rowSize * h;
    int fileSize = 54 + imgSize;
    uint8_t hdr[54];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 'B'; hdr[1] = 'M';
    hdr[2] = (uint8_t)(fileSize & 0xff); hdr[3] = (uint8_t)((fileSize >> 8) & 0xff);
    hdr[4] = (uint8_t)((fileSize >> 16) & 0xff); hdr[5] = (uint8_t)((fileSize >> 24) & 0xff);
    hdr[10] = 54;
    hdr[14] = 40;
    hdr[18] = (uint8_t)(w & 0xff); hdr[19] = (uint8_t)((w >> 8) & 0xff);
    hdr[20] = (uint8_t)((w >> 16) & 0xff); hdr[21] = (uint8_t)((w >> 24) & 0xff);
    hdr[22] = (uint8_t)(h & 0xff); hdr[23] = (uint8_t)((h >> 8) & 0xff);
    hdr[24] = (uint8_t)((h >> 16) & 0xff); hdr[25] = (uint8_t)((h >> 24) & 0xff);
    hdr[26] = 1; hdr[28] = 24;
    hdr[34] = (uint8_t)(imgSize & 0xff); hdr[35] = (uint8_t)((imgSize >> 8) & 0xff);
    hdr[36] = (uint8_t)((imgSize >> 16) & 0xff); hdr[37] = (uint8_t)((imgSize >> 24) & 0xff);
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    if (fwrite(hdr, 1, 54, f) != 54) { fclose(f); return false; }
    uint8_t pad[3] = {0, 0, 0};
    int padLen = rowSize - w * 3;
    for (int y = h - 1; y >= 0; --y) {
        for (int x = 0; x < w; ++x) {
            size_t i = ((size_t)y * w + x) * 3;
            uint8_t bgr[3] = {rgb[i + 2], rgb[i + 1], rgb[i]};
            if (fwrite(bgr, 1, 3, f) != 3) { fclose(f); return false; }
        }
        if (padLen > 0 && fwrite(pad, 1, padLen, f) != (size_t)padLen) { fclose(f); return false; }
    }
    fclose(f);
    return true;
}

struct GenJob {
    std::string modelPath;
    std::string prompt;
    std::string negPrompt;
    int width;
    int height;
    int steps;
    int seed;
    std::string outPath;
};

static void runJob(GenJob job) {
    g_pct.store(0);
    std::string err;
    if (!fileExists(job.modelPath)) {
        setError("no-model");
        g_state.store(3);
        return;
    }
    if (!ensureCtx(job.modelPath, err)) {
        setError(err);
        g_state.store(3);
        return;
    }
    sd_img_gen_opt_t* opt = sd_img_gen_opt_create();
    if (!opt) {
        setError("no-memory");
        g_state.store(3);
        return;
    }
    bool ok = true;
    if (sd_opt_set_string(opt, "prompt", job.prompt.c_str()) != SD_STATUS_OK) ok = false;
    // Negative prompt is best-effort: an unknown key must not fail the job.
    if (!job.negPrompt.empty()) (void)sd_opt_set_string(opt, "negative_prompt", job.negPrompt.c_str());
    if (ok && sd_opt_set_int(opt, "width", job.width) != SD_STATUS_OK) ok = false;
    if (ok && sd_opt_set_int(opt, "height", job.height) != SD_STATUS_OK) ok = false;
    if (ok && sd_opt_set_int(opt, "seed", job.seed) != SD_STATUS_OK) ok = false;
    if (ok && sd_opt_set_int(opt, "sample.steps", job.steps) != SD_STATUS_OK) ok = false;
    // sample.method / scheduler left unset: the engine picks the model default.
    sd_result_t* result = nullptr;
    sd_status_t st = SD_STATUS_OK;
    if (ok) st = sd_generate_image(g_ctx, opt, &result);
    sd_opt_free(opt);
    if (st == SD_STATUS_CANCELLED || g_cancelReq.load()) {
        if (result) sd_result_free(result);
        g_state.store(4);
        return;
    }
    if (st != SD_STATUS_OK || !result) {
        const char* e = sd_get_last_error();
        setError(e && *e ? e : "gen-failed");
        if (result) sd_result_free(result);
        g_state.store(3);
        return;
    }
    if (sd_result_get_image_count(result) < 1) {
        setError("no-image");
        sd_result_free(result);
        g_state.store(3);
        return;
    }
    const sd_tensor_t* img = sd_result_get_image(result, 0);
    bool wrote = false;
    if (img && sd_tensor_type(img) == SD_TENSOR_U8) {
        int64_t c = sd_tensor_dim(img, 0);
        int64_t w = sd_tensor_dim(img, 1);
        int64_t h = sd_tensor_dim(img, 2);
        const void* data = sd_tensor_data(img);
        if (c == 3 && w > 0 && h > 0 && data) {
            wrote = writeBmp(job.outPath.c_str(), (const uint8_t*)data, (int)w, (int)h);
        }
    }
    sd_result_free(result);
    if (!wrote) {
        setError("save-failed");
        g_state.store(3);
        return;
    }
    {
        std::lock_guard<std::mutex> l(g_mu);
        g_out = job.outPath;
    }
    g_pct.store(100);
    g_state.store(2);
}

static std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string r = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return r;
}

} // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_ayoush_studio_StudioGen_nativeImgVersion(JNIEnv* env, jclass) {
    return env->NewStringUTF("sd.cpp-upstream-cpu");
}

JNIEXPORT jint JNICALL
Java_com_ayoush_studio_StudioGen_nativeImgStart(
        JNIEnv* env, jclass,
        jstring modelPath, jstring prompt, jstring negPrompt,
        jint width, jint height, jint steps, jint seed, jstring outBmpPath) {
    int st = g_state.load();
    if (st == 1) return 1; // busy
    GenJob job;
    job.modelPath = jstr(env, modelPath);
    job.prompt = jstr(env, prompt);
    job.negPrompt = jstr(env, negPrompt);
    job.width = width > 0 ? width : 512;
    job.height = height > 0 ? height : 512;
    job.steps = steps > 0 ? steps : 20;
    job.seed = (int)seed;
    job.outPath = jstr(env, outBmpPath);
    if (!fileExists(job.modelPath)) return 2; // no model file
    g_cancelReq.store(false);
    setError("");
    {
        std::lock_guard<std::mutex> l(g_mu);
        g_out.clear();
    }
    g_pct.store(0);
    g_state.store(1);
    std::thread(runJob, job).detach();
    return 0;
}

JNIEXPORT jstring JNICALL
Java_com_ayoush_studio_StudioGen_nativeImgStatus(JNIEnv* env, jclass) {
    int st = g_state.load();
    const char* state = "idle";
    if (st == 1) state = "generating";
    else if (st == 2) state = "done";
    else if (st == 3) state = "error";
    else if (st == 4) state = "cancelled";
    std::string out;
    std::string err;
    {
        std::lock_guard<std::mutex> l(g_mu);
        out = g_out;
        err = g_error;
    }
    std::string json = "{\"state\":\"";
    json += state;
    json += "\",\"pct\":";
    json += std::to_string(g_pct.load());
    json += ",\"error\":\"";
    json += err;
    json += "\",\"out\":\"";
    json += out;
    json += "\"}";
    return env->NewStringUTF(json.c_str());
}

JNIEXPORT void JNICALL
Java_com_ayoush_studio_StudioGen_nativeImgCancel(JNIEnv* /*env*/, jclass) {
    g_cancelReq.store(true);
    if (g_ctx) sd_cancel_generation(g_ctx, SD_CANCEL_NEW_LATENTS);
}

} // extern "C"
