// One CPU thread, one word per local packet. No window, application context,
// file writes, clipboard, network client, persistent caches or input logs.
#include "onnxruntime_c_api.h"
#include <algorithm>
#include <array>
#include <utility>
#ifdef ARABIZI_BUILD_PREFIXES
#include "core/digits.h"
#include <iomanip>
#include <iostream>
#include <set>
#endif
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
#include "vocab.inc"
const OrtApi* api;
void check(OrtStatus* status) {
    if (status) {
        api->ReleaseStatus(status);
        throw 1;
    }
}
struct Model {
    OrtEnv* env = nullptr;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;
    OrtMemoryInfo* mem = nullptr;
    void load() {
        check(api->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "arabizi", &env));
        check(api->DisableTelemetryEvents(env));
        check(api->CreateSessionOptions(&options));
        check(api->SetIntraOpNumThreads(options, 1));
        check(api->SetInterOpNumThreads(options, 1));
        check(api->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"));
        auto dir = std::filesystem::read_symlink("/proc/self/exe").parent_path();
        check(api->CreateSession(env, (dir / "egyptian.onnx").c_str(), options, &session));
        check(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mem));
    }
    ~Model() {
        if (session)
            api->ReleaseSession(session);
        if (options)
            api->ReleaseSessionOptions(options);
        if (mem)
            api->ReleaseMemoryInfo(mem);
        if (env)
            api->ReleaseEnv(env);
    }
    std::string decode(std::string_view text) {
        std::array<int64_t, 48> ids{};
        if (text.empty() || text.size() > ids.size())
            return {};
        for (size_t i = 0; i < text.size(); ++i) {
            unsigned char c = text[i];
            if (!((c >= 'a' && c <= 'z') || (c >= '2' && c <= '9') || c == '\''))
                return {};
            ids[i] = token[c];
        }
        int64_t shape[2] = {1, static_cast<int64_t>(text.size())};
        OrtValue *input = nullptr, *output = nullptr;
        check(api->CreateTensorWithDataAsOrtValue(mem, ids.data(), text.size() * sizeof(int64_t),
                                                  shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                  &input));
        const char *inName = "ids", *outName = "best";
        const OrtValue* feed = input;
        auto* status = api->Run(session, nullptr, &inName, &feed, 1, &outName, 1, &output);
        api->ReleaseValue(input);
        check(status);
        OrtTensorTypeAndShapeInfo* info = nullptr;
        check(api->GetTensorTypeAndShape(output, &info));
        size_t count = 0;
        ONNXTensorElementDataType type;
        check(api->GetTensorShapeElementCount(info, &count));
        check(api->GetTensorElementType(info, &type));
        api->ReleaseTensorTypeAndShapeInfo(info);
        if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 || count > 2 * text.size())
            throw 1;
        void* data = nullptr;
        check(api->GetTensorMutableData(output, &data));
        auto* best = static_cast<const int64_t*>(data);
        std::string arabic;
        int64_t prev = -1;
        for (size_t i = 0; i < count; ++i) {
            const auto k = best[i];
            if (k == prev)
                continue;
            prev = k;
            if (k == 0)
                continue;
            if (k == 3)
                break;
            if (k < 4 || size_t(k) >= std::size(letter)) {
                arabic.clear();
                break;
            }
            const uint32_t c = letter[k];
            // Only return Arabic letters. Discard diacritics and reject partial
            // results, digits, punctuation, and unexpectedly inserted spaces.
            if (c >= 0x064b && c <= 0x0652)
                continue;
            if (!((c >= 0x621 && c <= 0x63a) || (c >= 0x641 && c <= 0x64a))) {
                arabic.clear();
                break;
            }
            arabic.push_back(static_cast<char>(0xc0 | (c >> 6)));
            arabic.push_back(static_cast<char>(0x80 | (c & 0x3f)));
        }
        api->ReleaseValue(output);
        return arabic;
    }
};
} // namespace

#ifdef ARABIZI_BUILD_PREFIXES
// Build input consists only of the project's public Latin spellings. Use the
// runtime's digit normalization and the same decoder for every table entry.
int main() {
    api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api)
        return 3;
    Model model;
    model.load();
    std::set<std::string> prefixes;
    std::string key;
    while (std::getline(std::cin, key)) {
        for (size_t n = 4; n < key.size() && n <= 24; ++n) {
            auto prefix = laren::core::modelSpelling(std::string_view(key).substr(0, n));
            if (prefix.size() <= 24)
                prefixes.insert(std::move(prefix));
        }
    }
    for (const auto& prefix : prefixes)
        std::cout << "{" << std::quoted(prefix) << "," << std::quoted(model.decode(prefix))
                  << "},\n";
    return std::cout.good() ? 0 : 1;
}
#else
namespace {
std::string predict(Model& model, std::string_view key) {
    static constexpr std::pair<std::string_view, std::string_view> prefixes[] = {
#include "prefixes.inc"
    };
    const auto it =
        std::lower_bound(std::begin(prefixes), std::end(prefixes), key,
                         [](const auto& entry, auto word) { return entry.first < word; });
    if (it != std::end(prefixes) && it->first == key)
        return std::string(it->second);
    return model.decode(key);
}
} // namespace

int main() {
    int kind = 0;
    socklen_t size = sizeof(kind);
    if (getsockopt(0, SOL_SOCKET, SO_TYPE, &kind, &size) || kind != SOCK_SEQPACKET)
        return 2;
    rlimit zero{0, 0};
    setrlimit(RLIMIT_CORE, &zero);
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    try {
        api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
        if (!api)
            return 3;
        Model model;
        model.load();
        model.decode("salam"); // Pay the first inference cost before signalling readiness.
        if (send(0, "+", 1, MSG_NOSIGNAL) != 1)
            return 0;
        pollfd fd{0, POLLIN, 0};
        char buf[64];
        while (poll(&fd, 1, 300000) > 0 && (fd.revents & POLLIN)) {
            auto n = recv(0, buf, sizeof(buf), 0);
            if (n <= 0)
                break;
            auto result = predict(model, std::string_view(buf, n));
            if (result.empty())
                result = "-";
            if (send(0, result.data(), result.size(), MSG_NOSIGNAL) < 0)
                break;
        }
    } catch (...) {
        return 4;
    }
}
#endif
