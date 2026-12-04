// HLE do sceGxm para o vitart: camada de ESTADO. Objetos (contexto, shader patcher, programas,
// render targets, sync objects) existem como blocos na memória do guest (para o jogo guardar
// ponteiros válidos) com o estado no host. Ainda não desenha: grava o que cada cena pede e
// conclui as notificações na hora, para o jogo seguir o laço. O renderizador Vulkan entra aqui.
#include "vitart.h"
#include "gxm_tex.h"
#include "gxm_texto.h"
#include "gxm_vk.h"
#include "gxm_window.h"
#include "pbr.h"
#include "video_hd.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_NO_STDIO_WARNINGS
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cerrno>
#include <iterator>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <deque>
#include <map>
#include <set>
#include <memory>
#include <thread>
#include <tuple>
#include <unordered_map>
#ifdef __ANDROID__
#include <fcntl.h>
#include <unistd.h>
#include "spirv-tools/libspirv.hpp"
#include "spirv-tools/optimizer.hpp"
#include <sys/resource.h>
#endif

namespace vt {
std::string mods_dir_for(const std::string &psarc_name); // hle_io.cpp: pasta dos mods

constexpr uint32_t SCE_OK = 0;
constexpr uint32_t GXM_ERROR_INVALID_POINTER = 0x805B0009u;
constexpr uint32_t GXM_ERROR_INVALID_VALUE = 0x805B0004u;

// ------------------------------------------------------------------ objetos
struct VertexProgram {
    uint32_t program = 0; // SceGxmProgram* no guest
    std::vector<uint8_t> attributes, streams;
    uint32_t attr_count = 0, stream_count = 0;
};
struct FragmentProgram {
    uint32_t program = 0, vertex_program = 0, output_format = 0, msaa = 0;
    std::vector<uint8_t> blend;
};
struct DrawCall {
    uint32_t prim, index_type, index_data, index_count, vprog, fprog;
};
struct Scene {
    uint32_t render_target = 0, color_surface = 0, depth_surface = 0;
    std::vector<DrawCall> draws;
};
struct Context {
    uint32_t vertex_ring = 0, vertex_ring_size = 0, vertex_ring_pos = 0;
    uint32_t fragment_ring = 0, fragment_ring_size = 0, fragment_ring_pos = 0;
    uint32_t vprog = 0, fprog = 0;
    uint32_t streams[16] = {};
    uint32_t textures[16] = {};
    uint32_t vuniform = 0, funiform = 0; // último default uniform buffer reservado
    uint32_t viewport_r[6] = {}, viewport_s[6] = {}; // argumentos crus (ABI de float ainda a confirmar)
    uint32_t depth_func = 7, depth_write = 1, cull = 0, two_sided = 0;
    gvk::Stencil stencil_front, stencil_back; // estado de stencil por face (frente/verso)
    bool in_scene = false;
    Scene scene;
};

static std::mutex g_gxm_mutex;
static std::unordered_map<uint32_t, std::shared_ptr<Context>> g_contexts;
static std::unordered_map<uint32_t, std::shared_ptr<VertexProgram>> g_vprogs;
static std::unordered_map<uint32_t, std::shared_ptr<FragmentProgram>> g_fprogs;
static std::unordered_map<uint32_t, uint32_t> g_program_ids; // id -> SceGxmProgram*
static std::unordered_map<std::string, uint32_t> g_vprog_cache, g_fprog_cache;
static std::unordered_map<uint32_t, uint32_t> g_id_of_program;

static uint32_t new_object(uint32_t size, const char *what) {
    const uint32_t a = galloc(Pool::kernel, size, 16, what);
    if (!a)
        fatal("sem memória para objeto GXM %s", what);
    std::memset(ptr<uint8_t>(a), 0, size);
    return a;
}

static std::shared_ptr<Context> context_of(uint32_t h) {
    const std::lock_guard<std::mutex> lock(g_gxm_mutex);
    auto it = g_contexts.find(h);
    return it == g_contexts.end() ? nullptr : it->second;
}

// ------------------------------------------------------- estatística de quadros
static std::atomic<uint64_t> g_scenes{ 0 }, g_draws{ 0 }, g_frames{ 0 };
static auto g_last_report = std::chrono::steady_clock::now();
static uint64_t g_last_frames = 0;

static void report_frame() {
    const uint64_t f = ++g_frames;
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::chrono::duration<double>(now - g_last_report).count();
    if (dt >= 5.0) {
        logf("vitart: gxm: %llu quadros (%.1f/s), %llu cenas, %llu desenhos no total", (unsigned long long)f,
            (f - g_last_frames) / dt, (unsigned long long)g_scenes.load(), (unsigned long long)g_draws.load());
        g_last_report = now;
        g_last_frames = f;
    }
}

// ============================================================ captura (diagnóstico)
// VITART_DUMP_FRAME=N e VITART_DUMP_DIR=dir: no N-ésimo quadro enviado, grava os descritores de
// textura usados nos desenhos (textures.txt) e a memória do jogo, para decodificar fora.
static uint32_t g_dump_frame = 0;
static std::string g_dump_dir;
static std::atomic<uint32_t> g_submitted{ 0 };
static std::map<std::string, uint32_t> g_dump_textures; // descritor de 16 bytes -> desenhos
static std::mutex g_dump_mutex;
static FILE *g_draws_json = nullptr, *g_draws_bin = nullptr;

static void dump_init() {
    if (const char *f = std::getenv("VITART_DUMP_FRAME")) g_dump_frame = (uint32_t)std::atoi(f);
    if (const char *d = std::getenv("VITART_DUMP_DIR")) g_dump_dir = d;
    if (g_dump_frame && g_dump_dir.empty()) g_dump_dir = "dump";
}
static bool dumping() { return g_dump_frame && g_submitted.load() + 1 == g_dump_frame; }
static void dump_texture(uint32_t t) {
    if (!t || !dumping()) return;
    const std::lock_guard<std::mutex> lock(g_dump_mutex);
    g_dump_textures[std::string(ptr<char>(t), 16)]++;
}
static void dump_write(uint32_t fb) {
    std::filesystem::create_directories(g_dump_dir);
    {
        std::ofstream f(g_dump_dir + "/textures.txt");
        const std::lock_guard<std::mutex> lock(g_dump_mutex);
        for (auto &[d, n] : g_dump_textures) {
            const uint32_t *w = reinterpret_cast<const uint32_t *>(d.data());
            char line[96];
            std::snprintf(line, sizeof line, "%08x %08x %08x %08x %u\n", w[0], w[1], w[2], w[3], n);
            f << line;
        }
    }
    dump_regions(g_dump_dir, 0x81000000u, 0xB0000000u);
    {
        const std::lock_guard<std::mutex> lock(g_dump_mutex);
        if (g_draws_json) { fclose(g_draws_json); fclose(g_draws_bin); g_draws_json = g_draws_bin = nullptr; }
    }
    logf("vitart: captura do quadro %u em %s: %zu texturas, framebuffer 0x%08x", g_dump_frame, g_dump_dir.c_str(),
        g_dump_textures.size(), fb);
}

// Captura completa dos desenhos do quadro (draws.jsonl + draws.bin) para rasterizar fora.
static uint64_t g_draws_bin_pos = 0;
static uint32_t blob(const void *p, uint32_t n) {
    const uint32_t off = (uint32_t)g_draws_bin_pos;
    fwrite(p, 1, n, g_draws_bin);
    g_draws_bin_pos += n;
    return off;
}
static void dump_draw(Context &c, uint32_t prim, uint32_t itype, uint32_t idata, uint32_t icount) {
    std::shared_ptr<VertexProgram> vp;
    std::shared_ptr<FragmentProgram> fp;
    {
        const std::lock_guard<std::mutex> lock(g_gxm_mutex);
        auto v = g_vprogs.find(c.vprog);
        auto f = g_fprogs.find(c.fprog);
        if (v != g_vprogs.end()) vp = v->second;
        if (f != g_fprogs.end()) fp = f->second;
    }
    const std::lock_guard<std::mutex> lock(g_dump_mutex);
    if (!g_draws_json) {
        std::filesystem::create_directories(g_dump_dir);
        g_draws_json = fopen((g_dump_dir + "/draws.jsonl").c_str(), "w");
        g_draws_bin = fopen((g_dump_dir + "/draws.bin").c_str(), "wb");
    }
    if (!vp || !g_draws_json) return;
    const uint32_t isz = (itype & 0x01000000u) ? 4 : 2;
    uint32_t maxi = 0;
    for (uint32_t i = 0; i < icount; i++) {
        const uint32_t v = isz == 4 ? rd32(idata + 4 * i) : *ptr<uint16_t>(idata + 2 * i);
        if (v > maxi) maxi = v;
    }
    const uint32_t ioff = blob(ptr<void>(idata), icount * isz);
    fprintf(g_draws_json, "{\"prim\":%u,\"isz\":%u,\"icount\":%u,\"ioff\":%u,\"maxi\":%u,\"vp\":%u,\"fp\":%u",
        prim >> 26, isz, icount, ioff, maxi, vp->program, fp ? fp->program : 0);
    fprintf(g_draws_json, ",\"streams\":[");
    for (uint32_t i = 0; i < vp->stream_count; i++) {
        const uint16_t stride = *reinterpret_cast<const uint16_t *>(&vp->streams[4 * i]);
        const uint16_t src = *reinterpret_cast<const uint16_t *>(&vp->streams[4 * i + 2]);
        const uint32_t n = (std::min)((uint32_t)stride * (maxi + 1), 8u << 20);
        const uint32_t off = c.streams[i] ? blob(ptr<void>(c.streams[i]), n) : 0;
        fprintf(g_draws_json, "%s{\"stride\":%u,\"src\":%u,\"off\":%u,\"size\":%u,\"addr\":%u}", i ? "," : "", stride, src, off,
            c.streams[i] ? n : 0, c.streams[i]);
    }
    fprintf(g_draws_json, "],\"attrs\":[");
    for (uint32_t i = 0; i < vp->attr_count; i++) {
        const uint8_t *a = &vp->attributes[8 * i];
        fprintf(g_draws_json, "%s[%u,%u,%u,%u,%u]", i ? "," : "", a[0] | (a[1] << 8), a[2] | (a[3] << 8), a[4], a[5], a[6] | (a[7] << 8));
    }
    const uint32_t vsize = rd32(vp->program + 0x64) * 4, fsize = fp ? rd32(fp->program + 0x64) * 4 : 0;
    const bool hv = c.vuniform && vsize, hf = c.funiform && fsize;
    const uint32_t vu = hv ? blob(ptr<void>(c.vuniform), vsize) : 0;
    const uint32_t fu = hf ? blob(ptr<void>(c.funiform), fsize) : 0;
    fprintf(g_draws_json, "],\"vu\":[%u,%u],\"fu\":[%u,%u],\"tex\":[", vu, hv ? vsize : 0, fu, hf ? fsize : 0);
    bool first = true;
    for (int i = 0; i < 16; i++)
        if (c.textures[i]) {
            const uint32_t *w = ptr<uint32_t>(c.textures[i]);
            fprintf(g_draws_json, "%s[%d,%u,%u,%u,%u]", first ? "" : ",", i, w[0], w[1], w[2], w[3]);
            first = false;
        }
    fprintf(g_draws_json, "],\"vpr\":[%u,%u,%u,%u,%u,%u],\"vps\":[%u,%u,%u,%u,%u,%u]", c.viewport_r[0], c.viewport_r[1],
        c.viewport_r[2], c.viewport_r[3], c.viewport_r[4], c.viewport_r[5], c.viewport_s[0], c.viewport_s[1], c.viewport_s[2],
        c.viewport_s[3], c.viewport_s[4], c.viewport_s[5]);
    const uint32_t blend = fp && fp->blend.size() == 4 ? *reinterpret_cast<const uint32_t *>(fp->blend.data()) : 0;
    const uint32_t cs = c.scene.color_surface;
    {
        const uint32_t dsurf = c.scene.depth_surface;
        const uint32_t fmt = dsurf ? rd32(dsurf) : 0;
        const bool has = dsurf && (fmt == 0x00022000u || fmt == 0x00066000u || fmt == 0x000EE000u || fmt == 0x01266000u ||
                                   rd32(dsurf + 12) != 0);
        const gvk::Stencil &f = c.stencil_front, &bk = c.two_sided ? c.stencil_back : c.stencil_front;
        fprintf(g_draws_json, ",\"st\":[%d,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]", has ? 1 : 0, f.func, f.fail, f.zfail,
                f.zpass, f.cmask, f.wmask, f.ref, bk.func, bk.fail, bk.zfail, bk.zpass, bk.cmask, bk.wmask, bk.ref);
    }
    fprintf(g_draws_json, ",\"blend\":%u,\"hasblend\":%d,\"outfmt\":%u,\"depth\":[%u,%u],\"cull\":%u,\"cs\":[%u,%u,%u,%u,%u],\"ds\":%u}\n",
        blend, fp && !fp->blend.empty() ? 1 : 0, fp ? fp->output_format : 0, c.depth_func, c.depth_write, c.cull,
        cs ? rd32(cs) : 0, cs ? rd32(cs + 8) : 0, cs ? rd32(cs + 12) : 0, cs ? rd32(cs + 16) : 0, cs ? rd32(cs + 20) : 0,
        c.scene.depth_surface ? rd32(c.scene.depth_surface + 8) : 0);
}


// =============================================================== renderizador (ao vivo)
// VITART_VULKAN=1 liga. O renderizador é o Vulkan ou o Direct3D 11 (gxm_backend.cpp): VITART_RENDERER ou
// renderer= no vitart_options.ini ("auto", "vulkan", "d3d11"). Os shaders vêm do cache gerado offline por
// tools/usse_build_cache.py (VITART_SPV_DIR, padrão "spv"; SPIR-V em .spv, DXBC em .dx11 com --d3d11), pelo
// FNV-1a de 64 bits do binário do programa; programa sem cache é gravado em <dir>/miss/<hash>.gxp para a
// próxima geração do cache, e o desenho fica de fora.
static uint32_t gxp_param(uint32_t prog, uint32_t i);
static int g_vk = -1; // -1 = ainda não decidido
static std::string g_spv_dir;
static std::string g_shader_ext = ".spv"; // ".dx11" no Direct3D 11
static std::mutex g_proj_lock;
static float g_last_proj[16];
static bool g_proj_ok = false;
static std::atomic<uint32_t> g_present_frame{0}; // quadros apresentados
static float g_last_vp[16];
static std::vector<std::pair<std::array<float, 16>, int>> g_tf_cur, g_tf_last;
static uint32_t g_tf_frame = 0;
// os g_Transforms[0] do último quadro inteiro, com quantos desenhos usaram cada um
int frame_transforms(float (*out)[16], int *count, int max) {
    std::lock_guard<std::mutex> lk(g_proj_lock);
    int n = 0;
    for (auto &e : g_tf_last) {
        if (n >= max) break;
        std::memcpy(out[n], e.first.data(), sizeof(float) * 16);
        count[n++] = e.second;
    }
    return n;
}
static uint32_t g_vp_frame = 0;
// g_ViewProjection do último desenho que a usou e há quantos quadros foi; false se nunca apareceu
bool last_view_projection(float out[16], uint32_t &age) {
    std::lock_guard<std::mutex> lk(g_proj_lock);
    if (!g_vp_frame) return false;
    std::memcpy(out, g_last_vp, sizeof g_last_vp);
    age = g_present_frame.load() - g_vp_frame;
    return true;
}
bool last_projection(float out[16]) {
    std::lock_guard<std::mutex> lk(g_proj_lock);
    if (g_proj_ok) std::memcpy(out, g_last_proj, sizeof g_last_proj);
    return g_proj_ok;
}
static std::mutex g_vk_mutex;
static std::unordered_map<uint32_t, std::shared_ptr<std::vector<uint32_t>>> g_spv; // programa -> SPIR-V
// Texturas decodificadas por descritor. O conteúdo no guest é conferido (hash) uma vez por quadro
// apresentado: o Bink escreve cada quadro do vídeo no mesmo endereço.
struct TexEntry {
    std::shared_ptr<std::vector<uint8_t>> px;
    uint64_t hash = 0;
    uint32_t checked = UINT32_MAX;
    uint32_t rw = 0, rh = 0; // tamanho do PNG do pack de texturas (0 = textura original)
    uint64_t tp_key = 0;      // PNG do pack sendo decodificado em segundo plano
    uint64_t mat_key = 0;     // material PBR da textura (pbr.h; 0 = sem material)
    bool kbm_alt = false;     // há versão de teclado/mouse ou de Xbox (texpack_kbm, texpack_xbox) desta textura
    int icon_mode = -1;       // modo de ícones com que foi montada (refeita quando o modo muda)
    bool kbm_used = false;    // o PNG em uso é o de teclado/mouse ou o de Xbox (outra textura na GPU)
    uint64_t qhash = 0;       // hash rápido (amostras) da última verificação completa
    bool font = false;        // é o atlas da fonte da interface (ver squeeze_text)
    uint8_t calma = 0;        // vezes seguidas que a conferência completa achou o mesmo conteúdo
    uint8_t trocas = 0;       // vezes que o conteúdo mudou no mesmo endereço (o vídeo muda a cada quadro)
};
// Chave (a do pack, com a paleta) do atlas da fonte da interface: "godofwareurope", 256x256, a única fonte dos
// dois jogos (o mesmo atlas em todos os WADs, conferido com tools/texpack_match.py).
constexpr uint64_t kFontKey = 0xdd387c3eceaf6c63ull;

// Pack de texturas (vitart-data/texpack/*/index.tsv, montado por tools/texpack_build.py a partir de um
// pack do PCSX2): chave = FNV-1a 64 de (largura, altura) + os primeiros min(4096, nível base) bytes da
// textura do Vita; valor = PNG em HD. Os PNGs decodificados passam de ~1,5 GB -> os parados há mais de
// 10 s saem da memória (recarregam se voltarem à cena).
static std::unordered_map<uint64_t, std::string> g_texpack;
static uint64_t g_texpack_bytes = 0;
// Opção "HD Textures" do menu de pausa: desligada, as texturas voltam às do Vita (o cache é refeito).
static std::atomic<bool> g_texpack_on{true}, g_texcache_flush{false};
void texpack_set_enabled(bool on) {
    if (g_texpack_on.exchange(on) != on) g_texcache_flush = true;
}
// Ícones de teclado e mouse (vitart-data/texpack_kbm/*/index.tsv, mesmo formato e mesma chave): com o
// teclado/mouse como último controle usado (input_kbm_active, hle_sys.cpp), as texturas com os botões do
// PlayStation trocam pelos PNGs com as teclas (tools/kbm_glyphs.py). Valem mesmo com "HD Textures" desligado.
// Com um controle XInput, os de vitart-data/texpack_xbox (botões do Xbox, tools/kbm_atlas.py --xbox); com um da Sony,
// os de texpack_ps5 (botões do PS5, --ps5).
// No mapa de jobs/PNGs as chaves levam um sal por variante, para não se confundirem com as do pack normal.
int input_icon_mode(); // hle_sys.cpp: 0 = PlayStation, 1 = teclado/mouse, 2 = Xbox, 3 = Switch
static std::unordered_map<uint64_t, std::string> g_texkbm; // chave com sal -> PNG
constexpr uint64_t kKbmSalt = 0x4B424D5F49434F4Eull;      // "KBM_ICON"
constexpr uint64_t kXboxSalt = 0x58424F585F49434Full;     // "XBOX_ICO"
constexpr uint64_t kPs5Salt = 0x5053355F49434F4Eull;      // "PS5_ICON"
constexpr uint64_t kSwitchSalt = 0x4E53575F49434F4Eull;   // "NSW_ICON" (texpack_switch, tools/kbm_atlas.py --switch)
static bool g_icon_atlas[4] = {}; // modo de ícones (0 PS5, 1 teclado, 2 Xbox, 3 Switch) com atlas instalado
// (lido pela thread de kbm_icons.cpp: só consulta; quem carrega os packs é a thread de renderização)
bool icon_atlas_available(int mode) { return mode >= 0 && mode < 4 && g_icon_atlas[mode]; }
static void texpack_load();
static const std::string &tp_path(uint64_t key) {
    auto it = g_texkbm.find(key);
    if (it != g_texkbm.end()) return it->second;
    // só leitura (sem o operator[], que inseria): também é chamada da thread do pack
    static const std::string vazio;
    auto jt = g_texpack.find(key);
    return jt != g_texpack.end() ? jt->second : vazio;
}
bool texpack_available() {
    texpack_load();
    return !g_texpack.empty();
}
static void texpack_load() {
    static bool done = false;
    if (done) return;
    // Só os packs do jogo em execução (texpack/gow1 no GoW1...): carregar todos fazia o pack do GoW1 trocar
    // texturas do GoW2 que têm o mesmo tamanho e o mesmo começo (as faixas estranhas no menu principal do GoW2).
    if (!game_id()) return; // nada carregado ainda; o jogo, quando abrir, carrega o dele
    done = true;
    const std::string want = game_tag();
    std::error_code ec;
    const std::filesystem::path root = std::filesystem::path(data_path()) / "texpack";
    for (auto &dir : std::filesystem::directory_iterator(root, ec)) {
        if (getenv("VITART_NO_TEXPACK") || dir.path().filename().string() != want) continue;
        std::ifstream f(dir.path() / "index.tsv");
        std::string line;
        size_t n = 0;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back(); // CRLF (ver os ícones abaixo)
            const size_t tab = line.find('\t');
            if (tab == std::string::npos) continue;
            g_texpack[std::strtoull(line.substr(0, tab).c_str(), nullptr, 16)] = (dir.path() / line.substr(tab + 1)).string();
            n++;
        }
        if (n) logf("vitart: pack de texturas %s: %zu texturas", dir.path().filename().string().c_str(), n);
    }
    // texturas dos mods do jogo em HD (<mods>/<id>/texpack, tools/mod_texpack.py): a chave é do conteúdo, então só
    // pegam com o mod ligado; o pack principal tem a vez se a chave for a mesma
    for (auto &dir : std::filesystem::directory_iterator(std::filesystem::path(mods_dir_for("")), ec)) {
        if (getenv("VITART_NO_TEXPACK")) break;
        std::ifstream ini(dir.path() / "mod.ini"), f(dir.path() / "texpack" / "index.tsv");
        std::string line;
        bool deste_jogo = false;
        while (std::getline(ini, line))
            if (line.rfind("game=", 0) == 0) deste_jogo = line.substr(5, want.size()) == want;
        if (!deste_jogo || !f) continue;
        size_t n = 0;
        while (std::getline(f, line)) {
            const size_t tab = line.find('\t');
            if (tab == std::string::npos || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (g_texpack.emplace(std::strtoull(line.substr(0, tab).c_str(), nullptr, 16), (dir.path() / "texpack" / line.substr(tab + 1)).string()).second) n++;
        }
        if (n) logf("vitart: pack de texturas do mod %s: %zu texturas", dir.path().filename().string().c_str(), n);
    }
    // VITART_TEXKBM_DIR / VITART_TEXXBOX_DIR (testes): outra pasta de ícones, sem mexer na instalada
    for (const auto &[env, sub, salt, what, mode] : {std::tuple{"VITART_TEXKBM_DIR", "texpack_kbm", kKbmSalt, "teclado e mouse", 1},
                                                     std::tuple{"VITART_TEXXBOX_DIR", "texpack_xbox", kXboxSalt, "Xbox", 2},
                                                     std::tuple{"VITART_TEXPS5_DIR", "texpack_ps5", kPs5Salt, "PS5", 0},
                                                     std::tuple{"VITART_TEXSWITCH_DIR", "texpack_switch", kSwitchSalt, "Switch", 3}}) {
        const char *kd = getenv(env);
        const std::filesystem::path kroot = kd && *kd ? std::filesystem::path(kd) : std::filesystem::path(data_path()) / sub;
        for (auto &dir : std::filesystem::directory_iterator(kroot, ec)) {
            if (dir.path().filename().string() != want) continue;
            std::ifstream f(dir.path() / "index.tsv");
            std::string line;
            size_t n = 0;
            while (std::getline(f, line)) {
                // index.tsv gravado no Windows (CRLF): sem tirar o \r o nome virava "font_ps5.png\r" e o Android não
                // achava o arquivo (errno 2) -- os ícones do PS5/Xbox/teclado/Switch saíam em branco nos dois jogos
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const size_t tab = line.find('\t');
                if (tab == std::string::npos || line[0] == '#') continue;
                g_texkbm[std::strtoull(line.substr(0, tab).c_str(), nullptr, 16) ^ salt] = (dir.path() / line.substr(tab + 1)).string();
                n++;
            }
            if (n) logf("vitart: ícones de %s %s: %zu texturas", what, dir.path().filename().string().c_str(), n), g_icon_atlas[mode] = true;
        }
    }
}
static uint64_t fnv64(const uint8_t *p, size_t n, uint64_t h = 0xCBF29CE484222325ull) {
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}
// Assinatura 16x16 (luminância pré-multiplicada pelo alfa, e o alfa) de uma imagem RGBA.
static std::vector<float> texsig(const uint8_t *px, uint32_t w, uint32_t h) {
    std::vector<float> v(512, 0.f), n(256, 0.f);
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++) {
            const uint8_t *p = px + 4 * ((size_t)y * w + x);
            const int c = (int)(y * 16 / h) * 16 + (int)(x * 16 / w);
            const float a = p[3] / 255.f;
            v[c] += (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) * a, v[256 + c] += p[3], n[c] += 1.f;
        }
    for (int c = 0; c < 256; c++)
        if (n[c] > 0) v[c] /= n[c], v[256 + c] /= n[c];
    return v;
}
static float texsig_corr(const std::vector<float> &a, const std::vector<float> &b) {
    double ma = 0, mb = 0;
    for (size_t i = 0; i < a.size(); i++) ma += a[i], mb += b[i];
    ma /= a.size(), mb /= b.size();
    double sab = 0, saa = 0, sbb = 0;
    for (size_t i = 0; i < a.size(); i++) sab += (a[i] - ma) * (b[i] - mb), saa += (a[i] - ma) * (a[i] - ma), sbb += (b[i] - mb) * (b[i] - mb);
    if (saa < 1e-6 && sbb < 1e-6) return 1.f; // as duas lisas
    return (float)(sab / std::sqrt(saa * sbb + 1e-9));
}
static std::unordered_map<uint64_t, bool> g_texpack_rejected; // chave -> PNG não parece a textura do Vita

// PNG do pack para esta textura, se houver e se for a mesma imagem (o Vita redesenhou algumas, como o
// HUD; o PS2 com o mesmo nome tinha outra arte e o PNG não encaixa). orig: a textura do Vita decodificada.
// Decodificação dos PNGs em segundo plano (até 3 ao mesmo tempo): no primeiro uso aparece a textura
// original e o HD entra quando fica pronto, sem engasgar a renderização ao entrar numa área nova.
struct TexpackJob {
    std::atomic<bool> done{false};
    std::shared_ptr<std::vector<uint8_t>> px;
    uint32_t w = 0, h = 0;
    // textura do Vita para o ajuste do alfa, feito na thread (antes era no thread do jogo, ao trocar)
    std::shared_ptr<const std::vector<uint8_t>> orig;
    uint32_t ow = 0, oh = 0;
    bool ajustado = false, recusado = false;
};
static bool texpack_ajustar(uint64_t key, const std::vector<uint8_t> &orig, uint32_t ow, uint32_t oh, TexpackJob &job);
static std::unordered_map<uint64_t, std::shared_ptr<TexpackJob>> g_tp_jobs;
static std::mutex g_tp_sem_mutex;
static std::condition_variable g_tp_sem_cv;
static int g_tp_running = 0;
// Versão de teclado/mouse (kKbmSalt) ou de Xbox (kXboxSalt) da textura (chave com sal), se houver; 0 = nenhuma.
static uint64_t texkbm_key(const gxmtex::Info &info, size_t base_bytes, uint64_t salt) {
    texpack_load();
    if (g_texkbm.empty() || !base_bytes) return 0;
    const uint32_t wh[2] = {info.width, info.height};
    const uint64_t key = fnv64(ptr<uint8_t>(info.data), std::min<size_t>(4096, base_bytes),
                               fnv64(reinterpret_cast<const uint8_t *>(wh), 8));
    if (info.base == 0x95000000u && info.palette) {
        const uint64_t kp = fnv64(ptr<uint8_t>(info.palette), 1024, key) ^ salt;
        if (g_texkbm.count(kp)) return g_texpack_rejected.count(kp) ? 0 : kp;
    }
    return g_texkbm.count(key ^ salt) && !g_texpack_rejected.count(key ^ salt) ? key ^ salt : 0;
}
static uint64_t texpack_key(const gxmtex::Info &info, size_t base_bytes) {
    texpack_load();
    if (g_texpack.empty() || !base_bytes || !g_texpack_on) return 0;
    const uint32_t wh[2] = {info.width, info.height};
    const uint64_t key = fnv64(ptr<uint8_t>(info.data), std::min<size_t>(4096, base_bytes),
                               fnv64(reinterpret_cast<const uint8_t *>(wh), 8));
    // Com paleta (P8), a chave inclui a paleta inteira: variantes de cor da mesma imagem são texturas
    // diferentes (tools/texpack_match.py). Índices antigos, sem a paleta, continuam valendo.
    if (info.base == 0x95000000u && info.palette) {
        const uint64_t kp = fnv64(ptr<uint8_t>(info.palette), 1024, key);
        if (g_texpack.count(kp)) return g_texpack_rejected.count(kp) ? 0 : kp;
    }
    return g_texpack.count(key) && !g_texpack_rejected.count(key) ? key : 0;
}
// VITART_TEXDUMP=dir (diagnóstico): cada textura (até 2048x2048) decodificada pela primeira vez vai para
// dir/<chave do pack>_<l>x<a>_<hash do conteúdo>.rgba (RGBA cru), com a chave como em texpack_key (com a paleta, se P8).
// Serve para montar entradas de pack (tools/texpack_*.py) para texturas que o pack do PS2 não cobre.
// PNG RGBA sem compressão (blocos "stored" do deflate): basta para o dump e não precisa de biblioteca.
static void write_png(const std::string &path, const uint8_t *rgba, uint32_t w, uint32_t h) {
    static uint32_t crc_tab[256];
    if (!crc_tab[1])
        for (uint32_t n = 0; n < 256; n++) {
            uint32_t c = n;
            for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_tab[n] = c;
        }
    std::vector<uint8_t> raw; // cada linha com o filtro 0 na frente
    raw.reserve((size_t)(w * 4 + 1) * h);
    for (uint32_t y = 0; y < h; y++) raw.push_back(0), raw.insert(raw.end(), rgba + (size_t)y * w * 4, rgba + (size_t)(y + 1) * w * 4);
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (size_t o = 0; o < raw.size() || o == 0;) {
        const size_t n = std::min<size_t>(65535, raw.size() - o);
        z.push_back(o + n == raw.size() ? 1 : 0);
        z.push_back(n & 255), z.push_back(n >> 8), z.push_back(~n & 255), z.push_back((~n >> 8) & 255);
        z.insert(z.end(), raw.begin() + o, raw.begin() + o + n);
        o += n;
        if (!n) break;
    }
    for (uint8_t c : raw) a = (a + c) % 65521, b = (b + a) % 65521;
    for (int s = 24; s >= 0; s -= 8) z.push_back(((b << 16 | a) >> s) & 255);
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    auto be = [](uint32_t v) { return std::array<uint8_t, 4>{(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v}; };
    auto chunk = [&](const char *tipo, const std::vector<uint8_t> &d) {
        const auto len = be((uint32_t)d.size());
        std::fwrite(len.data(), 1, 4, f);
        uint32_t c = 0xFFFFFFFFu;
        for (int i = 0; i < 4; i++) c = crc_tab[(c ^ (uint8_t)tipo[i]) & 255] ^ (c >> 8);
        for (uint8_t x : d) c = crc_tab[(c ^ x) & 255] ^ (c >> 8);
        std::fwrite(tipo, 1, 4, f);
        if (!d.empty()) std::fwrite(d.data(), 1, d.size(), f);
        const auto cc = be(~c);
        std::fwrite(cc.data(), 1, 4, f);
    };
    std::fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
    std::vector<uint8_t> ihdr;
    for (uint32_t v : {w, h}) { const auto x = be(v); ihdr.insert(ihdr.end(), x.begin(), x.end()); }
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0}); // 8 bits, RGBA
    chunk("IHDR", ihdr), chunk("IDAT", z), chunk("IEND", {});
    std::fclose(f);
}

// texdump=1 no ini (Settings.exe): as texturas originais do jogo, em PNG, em <dados>/texdump.
static void texdump(const gxmtex::Info &info, size_t base_bytes, const std::vector<uint8_t> &px) {
    static const char *env = getenv("VITART_TEXDUMP");
    static const bool png = !env && ini_flag("texdump", false);
    static const std::string dir_s = env ? std::string(env) : png ? data_path() + "/texdump" : std::string();
    const char *dir = dir_s.empty() ? nullptr : dir_s.c_str();
    if (!dir || !base_bytes || info.width * info.height > 2048 * 2048 || px.size() < 4ull * info.width * info.height) return;
    const uint32_t wh[2] = {info.width, info.height};
    uint64_t key = fnv64(ptr<uint8_t>(info.data), std::min<size_t>(4096, base_bytes), fnv64(reinterpret_cast<const uint8_t *>(wh), 8));
    if (info.base == 0x95000000u && info.palette) key = fnv64(ptr<uint8_t>(info.palette), 1024, key);
    // atlas com o começo igual (topo transparente) têm a mesma chave: o arquivo leva também o hash do conteúdo
    const uint64_t full = fnv64(ptr<uint8_t>(info.data), base_bytes, key);
    static std::set<uint64_t> seen;
    if (!seen.insert(full).second) return;
    std::filesystem::create_directories(dir);
    char name[80];
    std::snprintf(name, sizeof name, "/%016llx_%ux%u_%08x.%s", (unsigned long long)key, info.width, info.height, (uint32_t)full,
                  png ? "png" : "rgba");
    if (png) {
        write_png(std::string(dir) + name, px.data(), info.width, info.height);
    } else if (FILE *f = std::fopen((std::string(dir) + name).c_str(), "wb")) {
        std::fwrite(px.data(), 1, 4ull * info.width * info.height, f);
        std::fclose(f);
    }
}
// Limites do pack no celular (GameActivity, pela RAM e pela GPU; vitart_env.txt muda): VITART_TEXPACK_MAX = lado
// máximo em pixels (0 = o do PNG) e VITART_TEXPACK_MB = memória das imagens do pack na CPU. Cada PNG vira RGBA8: um de
// 4096 são 64 MB, e celular com 4-6 GB ou GPU de pouca banda (Mali) não aguenta o pack inteiro no tamanho do PC.
static uint32_t texpack_lado_max() {
    static const uint32_t v = [] { const char *e = getenv("VITART_TEXPACK_MAX"); return e ? (uint32_t)std::atoi(e) : 0u; }();
    return v;
}
static uint64_t texpack_orcamento() {
    static const uint64_t v = [] {
        const char *e = getenv("VITART_TEXPACK_MB");
        const uint64_t mb = e && std::atoi(e) > 0 ? (uint64_t)std::atoi(e) : 1536;
        return mb << 20;
    }();
    return v;
}
// metade em cada lado (média de 2x2), até caber em lado; devolve o novo tamanho em w/h
static void texpack_reduzir(std::vector<uint8_t> &px, uint32_t &w, uint32_t &h, uint32_t lado) {
    while (lado && (w > lado || h > lado) && w > 1 && h > 1) {
        const uint32_t nw = w / 2, nh = h / 2;
        std::vector<uint8_t> o((size_t)nw * nh * 4);
        for (uint32_t y = 0; y < nh; y++)
            for (uint32_t x = 0; x < nw; x++)
                for (int c = 0; c < 4; c++) {
                    const uint8_t *a = &px[((size_t)(2 * y) * w + 2 * x) * 4 + c], *b = a + (size_t)w * 4;
                    o[((size_t)y * nw + x) * 4 + c] = (uint8_t)((a[0] + a[4] + b[0] + b[4] + 2) / 4);
                }
        px.swap(o), w = nw, h = nh;
    }
}
static void texpack_start(uint64_t key, std::shared_ptr<const std::vector<uint8_t>> orig = nullptr, uint32_t ow = 0,
                          uint32_t oh = 0) {
    if (g_tp_jobs.count(key)) return;
    auto job = std::make_shared<TexpackJob>();
    job->orig = std::move(orig), job->ow = ow, job->oh = oh;
    g_tp_jobs[key] = job;
    const std::string path = tp_path(key);
    std::thread([job, path, key] {
        {
            std::unique_lock<std::mutex> l(g_tp_sem_mutex);
            g_tp_sem_cv.wait(l, [] { return g_tp_running < 3; });
            g_tp_running++;
        }
        int x = 0, y = 0, c = 0;
        stbi_uc *img = stbi_load(path.c_str(), &x, &y, &c, 4);
        if (!img) { // no celular o atlas de ícones do PS5 falhava pelo caminho: tenta de novo lendo o arquivo inteiro
            const int e = errno;
            const char *motivo = stbi_failure_reason();
            std::ifstream f(path, std::ios::binary);
            std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (!buf.empty()) img = stbi_load_from_memory(buf.data(), (int)buf.size(), &x, &y, &c, 4);
            logf("vitart: pack de texturas: %s falhou no stbi_load (%s, errno %d); da memória (%zu bytes): %s", path.c_str(),
                 motivo ? motivo : "?", e, buf.size(), img ? "ok" : (stbi_failure_reason() ? stbi_failure_reason() : "?"));
        }
        if (img) {
            job->px = std::make_shared<std::vector<uint8_t>>(img, img + (size_t)x * y * 4);
            job->w = (uint32_t)x, job->h = (uint32_t)y;
            stbi_image_free(img);
            texpack_reduzir(*job->px, job->w, job->h, texpack_lado_max());
            // Assinatura, alfa e recorte aqui, fora do thread do jogo: numa textura de 2048 px são 4 milhões de pixels
            // passados várias vezes, e feito na hora da troca travava o quadro a cada textura HD que chegava
            if (job->orig && !job->orig->empty()) {
                job->recusado = !texpack_ajustar(key, *job->orig, job->ow, job->oh, *job);
                job->ajustado = true;
            }
            job->orig.reset();
        } else {
            logf("vitart: pack de texturas: não abriu %s", path.c_str());
        }
        {
            std::lock_guard<std::mutex> l(g_tp_sem_mutex);
            g_tp_running--;
        }
        g_tp_sem_cv.notify_one();
        job->done = true;
    }).detach();
}
// PNG pronto para a chave: valida pelo conteúdo contra a textura original e devolve o HD (ou nulo).
static std::shared_ptr<std::vector<uint8_t>> texpack_take(uint64_t key, const gxmtex::Info &info,
                                                          const std::vector<uint8_t> &orig, uint32_t &w, uint32_t &h,
                                                          bool &finished) {
    finished = false;
    auto it = g_tp_jobs.find(key);
    if (it == g_tp_jobs.end()) return finished = true, nullptr;
    if (!it->second->done) return nullptr;
    auto job = it->second;
    g_tp_jobs.erase(it);
    finished = true;
    if (!job->px || orig.empty()) return nullptr;
    if (!job->ajustado) { // sem a original na partida (não deveria): ajusta aqui, como antes
        job->recusado = !texpack_ajustar(key, orig, info.width, info.height, *job);
        job->ajustado = true;
    }
    if (job->recusado) {
        g_texpack_rejected[key] = true;
        return nullptr;
    }
    w = job->w, h = job->h;
    g_texpack_bytes += job->px->size();
    static int logged = 0;
    if (logged++ < 5) logf("vitart: textura trocada pelo pack (%ux%u -> %ux%u)", info.width, info.height, w, h);
    return job->px;
}
// O ajuste do PNG à textura do Vita (roda na thread do pack). false = recusado (PNG vazio).
static bool texpack_ajustar(uint64_t key, const std::vector<uint8_t> &orig, uint32_t ow_, uint32_t oh_, TexpackJob &jb) {
    struct InfoWH { uint32_t width, height; } info{ow_, oh_};
    TexpackJob *job = &jb;
    const std::vector<float> so = texsig(orig.data(), info.width, info.height), sp = texsig(job->px->data(), job->w, job->h);
    static std::atomic<int> rejected{0};
    // O pack é feito por fãs: o PNG pode ser bem diferente da textura original e entra assim mesmo (o
    // usuário quer a troca). Só um PNG vazio (todo transparente) no lugar de uma textura visível fica de
    // fora: apagaria o objeto.
    double ao = 0, ap = 0;
    for (int c = 0; c < 256; c++) ao += so[256 + c], ap += sp[256 + c];
    if (ap < 0.01 * ao) {
        if (rejected++ < 8) logf("vitart: pack de texturas: %s recusado (PNG vazio)", tp_path(key).c_str());
        return false;
    }
    if (g_texkbm.count(key)) return true; // ícones de teclado e mouse: feitos sobre a textura do Vita, alfa já certo
    // Alfa na escala do Vita. O pack vem do PS2: lá 128 é opaco, e várias texturas usam o alfa para outra
    // coisa (valor uniforme, p. ex. 93, ou máscara de brilho), enquanto o shader do Vita lê o alfa como o
    // Vita o gravou. O PNG cru deixava inimigos meio transparentes e recortes onde o Vita não tem nenhum.
    //  - Vita com alfa uniforme: o PNG fica com esse mesmo alfa, constante;
    //  - desenho do alfa diferente (correlação < 0,55 nas 16x16 células, ou PNG sem recorte onde o Vita
    //    tem): o alfa vem da textura do Vita, ampliada (o recorte fica igual ao do jogo);
    //  - mesmo desenho: o alfa do PNG é escalado para a média do Vita (cortes e bordas em HD ficam).
    double mo = 0, mp = 0;
    for (int c = 0; c < 256; c++) mo += so[256 + c], mp += sp[256 + c];
    mo /= 256, mp /= 256;
    double vo = 0, vp = 0, cov = 0;
    for (int c = 0; c < 256; c++) {
        const double a = so[256 + c] - mo, b = sp[256 + c] - mp;
        vo += a * a, vp += b * b, cov += a * b;
    }
    const double sdo = std::sqrt(vo / 256), sdp = std::sqrt(vp / 256);
    const double corr = sdo > 1e-6 && sdp > 1e-6 ? cov / std::sqrt(vo * vp) : 0.0;
    uint8_t *px = job->px->data();
    const size_t npx = (size_t)job->w * job->h;
    static std::atomic<int> fixed{0};
    if (sdo < 6.0) {
        // O PNG tem recorte próprio onde o Vita é opaco (efeitos somados à tela, como o brilho das bolas de fogo
        // da Caixa de Pandora, fireefx): a cor da parte transparente do PNG é lixo (pontos brancos) e, com o alfa
        // constante, acendia o quadrado inteiro de cada partícula. A cor é multiplicada pelo alfa do PNG
        // (normalizado pelo máximo dele) antes: fora do recorte fica preto, que somado não aparece.
        // Só nos efeitos de fundo preto (borda escura na textura do Vita): nas superfícies o alfa do pack pode ser
        // máscara de brilho do PS2, e multiplicar escureceria a textura.
        double borda = 0;
        uint32_t nb = 0;
        for (uint32_t y = 0; y < info.height; y++)
            for (uint32_t x = 0; x < info.width; x++)
                if (y == 0 || x == 0 || y + 1 == info.height || x + 1 == info.width) {
                    const uint8_t *o = &orig[4 * ((size_t)y * info.width + x)];
                    borda += 0.299 * o[0] + 0.587 * o[1] + 0.114 * o[2], nb++;
                }
        if (sdp >= 6.0 && nb && borda / nb < 25.0) {
            uint8_t amax = 0;
            for (size_t i = 0; i < npx; i++) amax = std::max(amax, px[4 * i + 3]);
            if (amax) {
                for (size_t i = 0; i < npx; i++) {
                    const uint32_t k = std::min<uint32_t>(255u, px[4 * i + 3] * 255u / amax);
                    for (int c = 0; c < 3; c++) px[4 * i + c] = (uint8_t)((px[4 * i + c] * k + 127) / 255);
                }
                static std::atomic<int> pm{0};
                if (pm++ < 8) logf("vitart: pack de texturas: cor de %s multiplicada pelo recorte do PNG", tp_path(key).c_str());
            }
        }
        const uint8_t a = (uint8_t)std::lround(std::min(255.0, mo));
        for (size_t i = 0; i < npx; i++) px[4 * i + 3] = a;
        if (fixed++ < 8) logf("vitart: pack de texturas: alfa de %s = %u (uniforme como no Vita)", tp_path(key).c_str(), a);
    } else if (sdp < 6.0 || corr < 0.55) {
        const uint32_t ow = info.width, oh = info.height;
        for (uint32_t y = 0; y < job->h; y++) {
            const float fy = std::max(0.f, (y + 0.5f) * oh / job->h - 0.5f);
            const uint32_t y0 = std::min((uint32_t)fy, oh - 1), y1 = std::min(y0 + 1, oh - 1);
            const float ty = fy - y0;
            for (uint32_t x = 0; x < job->w; x++) {
                const float fx = std::max(0.f, (x + 0.5f) * ow / job->w - 0.5f);
                const uint32_t x0 = std::min((uint32_t)fx, ow - 1), x1 = std::min(x0 + 1, ow - 1);
                const float tx = fx - x0;
                auto A = [&](uint32_t xx, uint32_t yy) { return (float)orig[4 * ((size_t)yy * ow + xx) + 3]; };
                const float a = (A(x0, y0) * (1 - tx) + A(x1, y0) * tx) * (1 - ty) + (A(x0, y1) * (1 - tx) + A(x1, y1) * tx) * ty;
                px[4 * ((size_t)y * job->w + x) + 3] = (uint8_t)(a + 0.5f);
            }
        }
        if (fixed++ < 8) logf("vitart: pack de texturas: alfa de %s vindo do Vita (correlação %.2f)", tp_path(key).c_str(), corr);
    } else if (mp > 0.5 && std::fabs(mo / mp - 1.0) > 0.06) {
        const double k = mo / mp;
        for (size_t i = 3, n = job->px->size(); i < n; i += 4) px[i] = (uint8_t)std::min(255.0, px[i] * k + 0.5);
        if (fixed++ < 8) logf("vitart: pack de texturas: alfa de %s ajustado ao do Vita (x%.2f)", tp_path(key).c_str(), k);
    }
    return true;
}
static std::map<std::array<uint32_t, 4>, TexEntry> g_texcache;
static uint64_t content_hash(const uint8_t *p, size_t n, uint64_t h) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}
// Hash rápido do conteúdo: descritor, paleta, primeiros e últimos 2 KB e 64 trechos de 64 bytes espalhados.
// Conferir todos os bytes de todas as texturas a cada quadro custava ~2 ms no GoW2 (centenas de texturas por
// quadro); o completo agora roda a cada 16 quadros por textura, escalonado (ver o uso abaixo).
static uint64_t quick_hash(const uint32_t *desc, const uint8_t *p, size_t n, const uint8_t *pal) {
    uint64_t h = content_hash(reinterpret_cast<const uint8_t *>(desc), 16, 1469598103934665603ull);
    if (pal) h = content_hash(pal, 1024, h);
    if (n <= 8192) return content_hash(p, n, h);
    h = content_hash(p, 2048, h);
    h = content_hash(p + n - 2048, 2048, h);
    const size_t step = (n - 4096) / 64;
    for (size_t i = 0; i < 64; i++) h = content_hash(p + 2048 + i * step, 64, h);
    return h;
}
static uint64_t g_vk_draws = 0, g_vk_skipped = 0, g_pbr_draws = 0, g_text_draws = 0; // g_text_draws: texto estreitado (squeeze_text)
// Censo do que fica de fora (VITART_VK_CENSUS=1): primitivas por tipo e formatos de textura sem decodificador.
static std::map<std::string, uint64_t> g_census;
static bool census() {
    static const bool on = getenv("VITART_VK_CENSUS") != nullptr;
    return on;
}
// Tempo de CPU (ns) por etapa, zerado a cada relatório: onde o quadro gasta.
static std::atomic<uint64_t> g_t_draw{0}, g_t_gvk{0}, g_t_present{0}, g_t_idx{0}, g_t_attr{0}, g_t_tex{0};
static uint64_t now_ns() {
#if defined(__aarch64__)
    return vt_now_ns();
#endif
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef __ANDROID__
static void pacote_iniciar(const std::string &dir); // pacote dos shaders (mais abaixo)
#endif
static bool vk_on() {
    if (g_vk < 0) {
        const char *e = getenv("VITART_VULKAN");
        g_vk = e && *e == '1';
        if (g_vk) {
            const char *d = getenv("VITART_SPV_DIR");
            g_spv_dir = d ? d : "spv";
            const char *r = getenv("VITART_RENDERER");
            gvk::select_backend(r ? r : renderer_choice().c_str());
            if (!gvk::init(getenv("VITART_VK_VALIDATION") != nullptr, true)) {
                logf("vitart: renderizador indisponível: %s", gvk::last_error());
                g_vk = 0;
            } else {
                g_shader_ext = gvk::backend() == gvk::Backend::d3d11 ? ".dx11" : ".spv";
                logf("vitart: renderizador %s ligado (shaders em %s)", gvk::backend_name(), g_spv_dir.c_str());
#ifdef __ANDROID__
                pacote_iniciar(g_spv_dir);
#endif
            }
        }
    }
    return g_vk == 1;
}

// Nome do programa no cache: FNV-1a de 64 bits do binário (tools/usse_build_cache.py).
static std::string spv_name(uint32_t prog) {
    const uint32_t size = rd32(prog + 8);
    const uint8_t *b = ptr<uint8_t>(prog);
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint32_t i = 0; i < size; i++) h = (h ^ b[i]) * 0x100000001B3ull;
    char name[64];
    std::snprintf(name, sizeof name, "%016llx", (unsigned long long)h);
    return name;
}
#ifdef __ANDROID__
// Pacote dos shaders (<shaders>/_pacote.bin): no armazenamento do Android cada arquivo aberto passa pelo FUSE e
// custa milissegundos; abrir um .spv por programa no registro travava o carregamento do GOWShader por 9 s (Adreno
// 732) a 39 s (PowerVR GE8320, e o jogo abortava logo depois, com o áudio fora do tempo). O pacote junta os ~9.800
// .spv num arquivo só (índice + conteúdo), montado uma vez numa thread de fundo; depois, um open só e pread.
// Formato: "VTSP2\0\0\0", u32 n, u64 bytes da pasta (conferência), n x {u64 hash, u64 offset, u32 tamanho}, dados.
// Versão 2: cada shader entra OTIMIZADO (SPIRV-Tools, no próprio celular). Os shaders traduzidos do Vita imitam os
// registradores do chip com arrays enormes (pa[256], sa[512], temp[256], out[128], fpi[64]) zerados a cada execução;
// o compilador do Turnip os desmonta, mas os da Qualcomm e da Mali os deixam na memória, e cada registrador vira um
// acesso à memória: era o FPS muito abaixo do emulador nas Adreno 6xx e nas Mali. Os passos (os mesmos do PC)
// desmontam os arrays em valores e tiram o código morto (160 MB -> 54 MB); cada resultado passa pelo validador do
// Vulkan e, se falhar, fica o original. Assim vale para qualquer instalação, inclusive a pasta copiada do PC.
static std::atomic<bool> g_pacote_pronto{false};
static int g_pacote_fd = -1;
static std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> g_pacote_idx;
static bool pacote_carregar(const std::string &arq, uint32_t n_esperado, uint64_t bytes_esperados) {
    const int fd = ::open(arq.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char cab[20];
    uint32_t n = 0;
    uint64_t bytes = 0;
    if (::pread(fd, cab, 20, 0) != 20 || std::memcmp(cab, "VTSP2\0\0\0", 8) != 0) { ::close(fd); return false; }
    std::memcpy(&n, cab + 8, 4), std::memcpy(&bytes, cab + 12, 8);
    if (n != n_esperado || bytes != bytes_esperados) { ::close(fd); return false; }
    std::vector<uint8_t> idx((size_t)n * 20);
    if (::pread(fd, idx.data(), idx.size(), 20) != (ssize_t)idx.size()) { ::close(fd); return false; }
    std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> m;
    m.reserve(n);
    for (uint32_t i = 0; i < n; i++) {
        uint64_t h, off;
        uint32_t len;
        std::memcpy(&h, &idx[(size_t)i * 20], 8), std::memcpy(&off, &idx[(size_t)i * 20 + 8], 8), std::memcpy(&len, &idx[(size_t)i * 20 + 16], 4);
        m[h] = {off, len};
    }
    g_pacote_idx.swap(m);
    g_pacote_fd = fd;
    g_pacote_pronto = true;
    return true;
}
// um shader pelos passos do otimizador; false = fica o original
static bool spv_otimizar(const std::vector<uint32_t> &in, std::vector<uint32_t> &out) {
    static const std::vector<std::string> passos = {
        "--private-to-local", "--scalar-replacement=0", "--ssa-rewrite", "--ccp", "--simplify-instructions",
        "--copy-propagate-arrays", "--eliminate-dead-code-aggressive", "--eliminate-dead-inserts",
        "--eliminate-local-single-store", "--eliminate-local-multi-store", "--redundancy-elimination",
        "--eliminate-dead-code-aggressive"};
    spvtools::Optimizer opt(SPV_ENV_VULKAN_1_1);
    opt.SetMessageConsumer([](spv_message_level_t, const char *, const spv_position_t &, const char *) {});
    if (!opt.RegisterPassesFromFlags(passos)) return false;
    out.clear();
    if (!opt.Run(in.data(), in.size(), &out) || out.size() < 5) return false;
    spvtools::SpirvTools val(SPV_ENV_VULKAN_1_1);
    val.SetMessageConsumer([](spv_message_level_t, const char *, const spv_position_t &, const char *) {});
    return val.Validate(out);
}
static void pacote_iniciar(const std::string &dir) {
    if (getenv("VITART_SEM_PACOTE_SHADERS")) return;
    std::thread([dir] {
        const uint64_t t0 = now_ns();
        std::vector<std::pair<uint64_t, std::string>> arqs;
        uint64_t bytes = 0;
        std::error_code ec;
        for (auto &e : std::filesystem::directory_iterator(dir, ec)) {
            const std::string nome = e.path().filename().string();
            if (nome.size() != 20 || nome.compare(16, 4, ".spv") != 0) continue; // <16 hex>.spv (sem as variantes .pbr)
            char *fim = nullptr;
            const uint64_t h = std::strtoull(nome.substr(0, 16).c_str(), &fim, 16);
            arqs.push_back({h, e.path().string()});
            bytes += e.file_size(ec);
        }
        if (arqs.empty()) return;
        std::sort(arqs.begin(), arqs.end());
        const std::string arq = dir + "/_pacote.bin";
        if (pacote_carregar(arq, (uint32_t)arqs.size(), bytes)) {
            logf("vitart: shaders pelo pacote (%zu, %.0f MB)", arqs.size(), bytes / 1048576.0);
            return;
        }
        // monta (uma vez; refaz se a pasta mudar): escreve num temporário e renomeia no fim
        const std::string tmp = arq + ".tmp";
        FILE *o = std::fopen(tmp.c_str(), "wb");
        if (!o) return;
        const uint32_t n = (uint32_t)arqs.size();
        std::vector<uint8_t> idx((size_t)n * 20);
        std::fwrite("VTSP2\0\0\0", 1, 8, o);
        std::fwrite(&n, 4, 1, o);
        std::fwrite(&bytes, 8, 1, o);
        std::fwrite(idx.data(), 1, idx.size(), o);
        uint64_t off = 20 + idx.size();
        bool ok = true;
        // em blocos: várias threads leem e otimizam, a gravação segue a ordem do índice
        static const bool sem_otimizar = getenv("VITART_SEM_OTIMIZAR_SHADERS") != nullptr;
        const unsigned nt = std::max(1u, std::min(4u, std::thread::hardware_concurrency() / 2));
        std::atomic<uint32_t> otimizados{0}, falhas{0};
        uint64_t depois = 0;
        constexpr uint32_t kBloco = 256;
        for (uint32_t b0 = 0; b0 < n && ok; b0 += kBloco) {
            const uint32_t b1 = std::min(n, b0 + kBloco);
            std::vector<std::vector<uint32_t>> res(b1 - b0);
            std::atomic<uint32_t> prox{b0};
            auto trabalho = [&] {
                setpriority(PRIO_PROCESS, 0, 10); // fundo: não disputa os núcleos com o jogo
                std::vector<uint32_t> in;
                for (uint32_t i; (i = prox++) < b1;) {
                    std::ifstream f(arqs[i].second, std::ios::binary);
                    std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    in.assign(raw.size() / 4, 0);
                    if (!in.empty()) std::memcpy(in.data(), raw.data(), in.size() * 4);
                    std::vector<uint32_t> &o2 = res[i - b0];
                    if (!sem_otimizar && in.size() >= 5 && spv_otimizar(in, o2)) otimizados++;
                    else {
                        if (!sem_otimizar) falhas++;
                        o2 = in;
                    }
                }
            };
            std::vector<std::thread> ts;
            for (unsigned k = 1; k < nt; k++) ts.emplace_back(trabalho);
            trabalho();
            for (auto &t : ts) t.join();
            for (uint32_t i = b0; i < b1 && ok; i++) {
                const std::vector<uint32_t> &c = res[i - b0];
                const uint32_t len = (uint32_t)c.size() * 4;
                std::memcpy(&idx[(size_t)i * 20], &arqs[i].first, 8), std::memcpy(&idx[(size_t)i * 20 + 8], &off, 8);
                std::memcpy(&idx[(size_t)i * 20 + 16], &len, 4);
                ok = std::fwrite(c.data(), 1, len, o) == len;
                off += len, depois += len;
            }
        }
        if (!sem_otimizar)
            logf("vitart: shaders otimizados no celular: %u (%u ficaram como estavam), %.0f MB -> %.0f MB", (uint32_t)otimizados,
                 (uint32_t)falhas, bytes / 1048576.0, depois / 1048576.0);
        ok = ok && std::fseek(o, 20, SEEK_SET) == 0 && std::fwrite(idx.data(), 1, idx.size(), o) == idx.size();
        ok = std::fclose(o) == 0 && ok;
        if (!ok) { std::remove(tmp.c_str()); return; }
        std::remove(arq.c_str());
        if (std::rename(tmp.c_str(), arq.c_str()) != 0) return;
        if (pacote_carregar(arq, n, bytes))
            logf("vitart: pacote de shaders montado: %u em %.1f s (%.0f MB)", n, (now_ns() - t0) / 1e9, bytes / 1048576.0);
    }).detach();
}
static std::shared_ptr<std::vector<uint32_t>> pacote_ler(const std::string &nome) {
    if (!g_pacote_pronto || nome.size() < 16) return nullptr;
    const uint64_t h = std::strtoull(nome.substr(0, 16).c_str(), nullptr, 16);
    auto it = g_pacote_idx.find(h);
    if (it == g_pacote_idx.end() || it->second.second < 20) return nullptr;
    auto code = std::make_shared<std::vector<uint32_t>>(it->second.second / 4);
    if (::pread(g_pacote_fd, code->data(), code->size() * 4, (off_t)it->second.first) != (ssize_t)(code->size() * 4)) return nullptr;
    return code;
}
#endif

static std::shared_ptr<std::vector<uint32_t>> spv_read(const std::string &path) {
#ifdef __ANDROID__
    {   // <dir>/<hash>.spv: do pacote, se já está pronto
        const size_t barra = path.find_last_of('/');
        const std::string nome = barra == std::string::npos ? path : path.substr(barra + 1);
        if (nome.size() == 20 && nome.compare(16, 4, ".spv") == 0)
            if (auto c = pacote_ler(nome)) return c;
    }
#endif
    std::ifstream f(path, std::ios::binary);
    if (!f) return nullptr;
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (raw.size() < 20) return nullptr;
    auto code = std::make_shared<std::vector<uint32_t>>(raw.size() / 4);
    std::memcpy(code->data(), raw.data(), code->size() * 4);
    return code;
}

static std::shared_ptr<std::vector<uint32_t>> spv_of(uint32_t prog) {
    auto it = g_spv.find(prog);
    if (it != g_spv.end()) return it->second;
    const uint32_t size = rd32(prog + 8);
    const uint8_t *b = ptr<uint8_t>(prog);
    const std::string name = spv_name(prog);
    std::shared_ptr<std::vector<uint32_t>> code = spv_read(g_spv_dir + "/" + name + g_shader_ext);
    if (!code) {
        std::filesystem::create_directories(g_spv_dir + "/miss");
        std::ofstream o(g_spv_dir + "/miss/" + name + ".gxp", std::ios::binary);
        o.write(reinterpret_cast<const char *>(b), size);
        logf("vitart: programa 0x%08x sem %s no cache (%s)", prog, g_shader_ext.c_str() + 1, name.c_str());
    } else if (getenv("VITART_D3D11_LOG")) {
        logf("d3d11 dbg: programa %s -> %p", name.c_str(), (const void *)code->data()); // casa com o fs/vs do registro
    }
    return g_spv[prog] = code;
}

// ------------------------------------------------------------------ PBR (pbr.h, docs/pbr.md)
// Variante PBR do fragmento (<hash>.pbr.spv, gerada pelo usse_build_cache.py); nula se não existe.
static std::unordered_map<uint32_t, std::shared_ptr<std::vector<uint32_t>>> g_spv_pbr;
// VITART_PBR_AB=1 com VITART_VK_DUMP: depois de cada captura, 4 quadros sem PBR e o último também é gravado
// (comparar com e sem PBR na mesma cena, um quadro de distância).
static bool g_pbr_ab_off = false;
// Por que um desenho com textura difusa não recebeu PBR (relatório a cada 10 s): sem material, blend,
// sem variante .pbr.spv, sem projeção em perspectiva.
static uint64_t g_pbr_why[4] = {};
static std::map<uint32_t, uint64_t> g_pbr_blends; // blends recusados (diagnóstico)
static std::shared_ptr<std::vector<uint32_t>> spv_pbr_of(uint32_t prog) {
    auto it = g_spv_pbr.find(prog);
    if (it != g_spv_pbr.end()) return it->second;
    auto code = spv_read(g_spv_dir + "/" + spv_name(prog) + ".pbr" + g_shader_ext);
    static int missing = 0;
    if (!code) {
        // o .spv normal pode ter vindo de uma captura que não existe mais: o programa vai para miss/ e a
        // próxima rodada do usse_build_cache.py gera a variante (sem textura difusa ele só o ignora)
        const std::string gxp = g_spv_dir + "/miss/" + spv_name(prog) + ".gxp";
        std::error_code ec;
        if (!std::filesystem::exists(gxp, ec)) {
            std::filesystem::create_directories(g_spv_dir + "/miss", ec);
            std::ofstream o(gxp, std::ios::binary);
            o.write(reinterpret_cast<const char *>(ptr<uint8_t>(prog)), rd32(prog + 8));
        }
        if (missing++ < 3)
            logf("vitart: PBR: sem %s.pbr%s no cache (rode tools/usse_build_cache.py de novo)", spv_name(prog).c_str(),
                 g_shader_ext.c_str());
    }
    return g_spv_pbr[prog] = code;
}
// O que o PBR lê dos parâmetros de um programa: o recurso da textura difusa (fragmento) e as palavras
// de g_Projection e das luzes no default uniform buffer (vértice, contêiner 14).
struct PbrProgInfo {
    int diffuse = -1;
    pbr::VertexInfo vi;
};
static const PbrProgInfo &pbr_prog(uint32_t prog) {
    static std::unordered_map<uint32_t, PbrProgInfo> cache;
    auto it = cache.find(prog);
    if (it != cache.end()) return it->second;
    PbrProgInfo info;
    const uint32_t n = rd32(prog + 0x24);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t p = gxp_param(prog, i);
        const char *name = gstr(p + rd32(p));
        const uint32_t cat = *ptr<uint8_t>(p + 4) & 15, cont = *ptr<uint8_t>(p + 5) >> 4;
        const int res = (int)rd32(p + 12);
        if (cat == 2 && !std::strcmp(name, "sTextureSampler")) info.diffuse = res;
        if (cat == 1 && cont != 14 && !std::strcmp(name, "g_Transforms")) {
            // fora do contêiner 14: o buffer do contêiner começa no byte ldst_val do bloco (tabela em +0x78/+0x7C)
            const uint32_t nb = rd32(prog + 0x78), tb = prog + 0x7C + rd32(prog + 0x7C);
            for (uint32_t b = 0; b < nb && b < 16; b++)
                if ((rd32(tb + 8 * b) & 0xFFFF) == cont) info.vi.transforms = (int)(rd32(tb + 8 * b + 4) / 4) + res;
            continue;
        }
        if (cat != 1 || cont != 14) continue;
        if (!std::strcmp(name, "g_Projection")) info.vi.proj = res;
        else if (!std::strcmp(name, "g_ViewProjection")) info.vi.view_proj = res;
        else if (!std::strcmp(name, "g_Transforms")) info.vi.transforms = res;
        else if (!std::strcmp(name, "g_LightDir")) info.vi.light_dir = res;
        else if (!std::strcmp(name, "g_LightColor")) info.vi.light_color = res;
        else if (!std::strcmp(name, "g_Ambient")) info.vi.ambient = res;
    }
    return cache[prog] = info;
}
// O PBR só entra em superfícies opacas: sem blend, ONE/ZERO ou o pré-multiplicado ONE/ONE_MINUS_SRC_ALPHA,
// que é o modo do GoW para o cenário e os personagens (0x0051110f, medido: 90% dos desenhos com material).
// Aditivo, multiplicativo (fogo, brilho, sombras pintadas) e o alfa comum SRC_ALPHA (névoa, fumaça, chuva)
// ficam com a cor original: com PBR a névoa sumia.
static bool pbr_blend_ok(const gvk::Draw &d) {
    if (!d.has_blend || ((d.blend >> 8) & 15) == 0) return true;
    const uint32_t src = (d.blend >> 16) & 15, dst = (d.blend >> 20) & 15;
    return src == 1 && (dst == 0 || dst == 5);
}

// Formato de atributo (SceGxmAttributeFormat) -> float, normalizado quando pedido.
static float attr_value(const uint8_t *p, uint32_t fmt, uint32_t i) {
    switch (fmt) {
    case 0: return p[i];
    case 1: return (int8_t)p[i];
    case 2: return reinterpret_cast<const uint16_t *>(p)[i];
    case 3: return reinterpret_cast<const int16_t *>(p)[i];
    case 4: return p[i] / 255.0f;
    case 5: return (int8_t)p[i] / 127.0f;
    case 6: return reinterpret_cast<const uint16_t *>(p)[i] / 65535.0f;
    case 7: return reinterpret_cast<const int16_t *>(p)[i] / 32767.0f;
    case 8: {
        const uint16_t hbits = reinterpret_cast<const uint16_t *>(p)[i];
        const uint32_t s = (hbits >> 15) & 1, e = (hbits >> 10) & 31, m = hbits & 1023;
        float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float)(m | 1024), (int)e - 25);
        return s ? -v : v;
    }
    case 9: return reinterpret_cast<const float *>(p)[i];
    default: return 0.0f;
    }
}
static uint32_t attr_size(uint32_t fmt) { return fmt <= 1 || fmt == 4 || fmt == 5 ? 1 : fmt == 9 ? 4 : 2; }

// O GoW empacota vértices sem alinhamento: stride 19, com half floats nos bytes 3 e 11. O Vulkan exige que o
// endereço de cada componente seja múltiplo do tamanho dele; a NVIDIA lê assim mesmo, a AMD (RADV, AMDVLK, Steam
// Deck) busca do endereço arredondado e o vértice vira lixo: cores de arco-íris por triângulo na geometria
// iluminada (captura F9 de uma RX 9070 XT, quadro 27790: 610 de 675 desenhos). Os streams com atributo
// desalinhado são copiados para um layout alinhado a 4 bytes (só os atributos usados, na mesma ordem).
// hash rápido de um trecho de memória (8 bytes por vez): conferir se o vértice mudou
static uint64_t hash_rapido(const uint8_t *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ n;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    uint64_t w = 0;
    std::memcpy(&w, p + i, n - i);
    h = (h ^ w) * 0xc4ceb9fe1a85ec53ull;
    return h ^ (h >> 29);
}

// O "1" do quarto componente em cada formato (o que o Vulkan põe no w quando o formato tem 3 componentes)
static void attr_one(uint8_t *p, uint32_t fmt) {
    switch (fmt) {
    case 0: case 1: p[0] = 1; break;
    case 2: case 3: { const uint16_t v = 1; std::memcpy(p, &v, 2); break; }
    case 4: p[0] = 255; break;
    case 5: p[0] = 127; break;
    case 6: { const uint16_t v = 65535; std::memcpy(p, &v, 2); break; }
    case 7: { const uint16_t v = 32767; std::memcpy(p, &v, 2); break; }
    case 8: { const uint16_t v = 0x3C00; std::memcpy(p, &v, 2); break; }
    case 9: { const float v = 1.f; std::memcpy(p, &v, 4); break; }
    default: break;
    }
}

// expand (por atributo, na ordem de attrs): formato de 3 componentes que a GPU não lê como vértice (o driver da
// Qualcomm não tem R8G8B8/R16G16B16) vai com 4, o quarto = 1. Antes, um atributo assim mandava o desenho inteiro
// para a conversão em float na CPU (4 a 10 ms por quadro numa Adreno 619).
static void realign_streams(std::vector<gvk::VertexStream> &streams, std::vector<gvk::VertexAttr> &attrs, uint32_t nv,
                            std::vector<std::vector<uint8_t>> &store, const std::vector<uint8_t> *expand = nullptr) {
    static const bool off = getenv("VITART_VK_NO_REALIGN") != nullptr; // comparação: o layout cru como antes
    struct Realinhado {
        uint64_t h = 0;
        std::vector<uint8_t> out;
    };
    static thread_local std::unordered_map<uint64_t, Realinhado> cache;
    static thread_local size_t cache_bytes = 0;
    // teto de memória: esvazia antes de olhar os streams deste desenho (nenhum ponteiro dele aponta para o cache ainda;
    // os desenhos anteriores já foram copiados para o anel pelo gvk::draw)
    if (cache_bytes > (96u << 20) || cache.size() > 20000) cache.clear(), cache_bytes = 0;
    for (uint32_t b = 0; b < streams.size(); b++) {
        gvk::VertexStream &st = streams[b];
        bool bad = false, alarga = false;
        std::vector<gvk::VertexAttr *> mine;
        std::vector<uint8_t> exp_mine;
        for (size_t ai = 0; ai < attrs.size(); ai++) {
            gvk::VertexAttr &a = attrs[ai];
            if (a.stream != b) continue;
            mine.push_back(&a);
            const uint8_t e = expand && ai < expand->size() ? (*expand)[ai] : 0;
            exp_mine.push_back(e);
            if (e) alarga = true;
            const uint32_t cs = attr_size(a.fmt);
            if (a.offset % cs || st.stride % cs) bad = true;
        }
        if (off && !alarga) continue;
        if ((!bad && !alarga) || mine.empty()) continue;
        {   // em ordem de offset, levando junto a marca de alargar
            std::vector<size_t> ord(mine.size());
            for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return mine[x]->offset < mine[y]->offset; });
            std::vector<gvk::VertexAttr *> m2;
            std::vector<uint8_t> e2;
            for (size_t i : ord) m2.push_back(mine[i]), e2.push_back(exp_mine[i]);
            mine.swap(m2), exp_mine.swap(e2);
        }
        std::vector<uint32_t> old_off(mine.size()), bytes(mine.size()), copia(mine.size());
        uint32_t cur = 0;
        for (size_t i = 0; i < mine.size(); i++) {
            old_off[i] = mine[i]->offset;
            const uint32_t cs = attr_size(mine[i]->fmt);
            bytes[i] = cs * mine[i]->comps;             // no layout novo (4 componentes se alargado)
            copia[i] = exp_mine[i] == 1 ? cs * 3 : bytes[i]; // o que vem do vértice original
            mine[i]->offset = cur;
            cur = (cur + bytes[i] + 3) & ~3u;
        }
        const uint32_t ns = cur ? cur : 4;
        // Cache por conteúdo: as malhas do GoW (vértices de 11 e 19 bytes) são as mesmas quadro após quadro, e
        // copiar cada vértice atributo por atributo em todo desenho custava 4 a 10 ms por quadro numa Adreno 619.
        // Conferir o conteúdo (hash rápido do trecho de origem) é várias vezes mais barato que refazer a cópia.
        static const bool sem_cache = getenv("VITART_VK_NO_REALIGN_CACHE") != nullptr;
        uint64_t chave = ((uint64_t)(uintptr_t)st.data * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)st.stride << 1) ^ ((uint64_t)nv << 20) ^
                         ((uint64_t)ns << 48);
        for (size_t i = 0; i < mine.size(); i++)
            chave = (chave ^ (old_off[i] | (uint64_t)copia[i] << 12 | (uint64_t)exp_mine[i] << 24 | (uint64_t)mine[i]->offset << 32 |
                              (uint64_t)mine[i]->fmt << 48)) * 1099511628211ull;
        const uint64_t hs = sem_cache ? 0 : hash_rapido(st.data, st.size);
        if (!sem_cache) {
            auto it = cache.find(chave);
            if (it != cache.end() && it->second.h == hs && it->second.out.size() == (size_t)nv * ns) {
                st.data = it->second.out.data();
                st.stride = ns;
                st.size = (uint32_t)it->second.out.size();
                continue;
            }
        }
        std::vector<uint8_t> &dst = sem_cache ? store.emplace_back((size_t)nv * ns, 0) : cache[chave].out;
        if (!sem_cache) {
            cache_bytes -= std::min(cache_bytes, dst.size());
            dst.assign((size_t)nv * ns, 0);
            cache_bytes += dst.size();
            cache[chave].h = hs;
        }
        for (uint32_t v = 0; v < nv; v++) {
            const uint8_t *src = st.data + (size_t)v * st.stride;
            uint8_t *out = dst.data() + (size_t)v * ns;
            for (size_t i = 0; i < mine.size(); i++) {
                if (exp_mine[i] & 0x10) { // formato sem suporte: este atributo vira float (o resto segue cru)
                    const uint32_t f0 = exp_mine[i] & 0x0F;
                    float *o = reinterpret_cast<float *>(out + mine[i]->offset);
                    for (uint32_t ch = 0; ch < mine[i]->comps; ch++) o[ch] = attr_value(src + old_off[i], f0, ch);
                    continue;
                }
                std::memcpy(out + mine[i]->offset, src + old_off[i], copia[i]);
                if (exp_mine[i] == 1) attr_one(out + mine[i]->offset + copia[i], mine[i]->fmt);
            }
        }
        static bool avisou = false;
        if (!avisou) {
            avisou = true;
            vt::logf("vitart: vértices desalinhados realinhados (stride %u -> %u; exigência do Vulkan, a AMD lê lixo sem isso)",
                     st.stride, ns);
        }
        st.data = dst.data();
        st.stride = ns;
        st.size = (uint32_t)dst.size();
    }
}

// Texto na proporção certa. A interface (FLP) é feita para 4:3 e o jogo estica tudo na largura do alvo 16:9; as
// letras saíam 1,33x mais largas. O shader da interface repassa a posição (a CPU do jogo já manda em coordenada
// de tela), então dá para estreitar aqui, numa cópia dos vértices: os glifos de cada desenho com o atlas da fonte
// viram linhas (triângulos ligados = um glifo; glifos lado a lado na mesma altura = uma linha) e cada linha
// encolhe na largura em volta da âncora: o centro se ela está centralizada na tela, senão a borda do lado em que
// está. Espaçamento e alinhamento continuam os do jogo; molduras, barras e ícones de malha ficam como estão.
// VITART_TEXTO_ESTICADO=1 desliga.
// Shader que repassa a posição (a interface: a CPU do jogo já manda em coordenada de tela): location do atributo
// "position" e nenhuma matriz nos uniforms; -1 se não é. Em cache por programa.
static int ui_pos_attr(uint32_t prog) {
    static std::unordered_map<uint32_t, int> cache;
    auto it = cache.find(prog);
    if (it != cache.end()) return it->second;
    int pos = -1, k = 0;
    bool matriz = false;
    std::string nomes;
    const uint32_t np = rd32(prog + 0x24);
    for (uint32_t i = 0; i < np; i++) {
        const uint32_t p = gxp_param(prog, i);
        const uint32_t cat = *ptr<uint8_t>(p + 4) & 15;
        std::string name = gstr(p + rd32(p));
        nomes += (nomes.empty() ? "" : " ") + name;
        for (char &ch : name) ch = (char)std::tolower((unsigned char)ch);
        if (cat == 0) {
            if (pos < 0 && name.find("position") != std::string::npos) pos = k;
            k++;
        } else if (cat == 1 && (name.find("proj") != std::string::npos || name.find("transform") != std::string::npos ||
                                name.find("world") != std::string::npos || name.find("view") != std::string::npos ||
                                name.find("mat") != std::string::npos)) {
            matriz = true;
        }
    }
    if (matriz) pos = -1;
    if (getenv("VITART_UI_LOG") && pos >= 0) logf("vitart: shader de interface 0x%08x: %s", prog, nomes.c_str());
    return cache[prog] = pos;
}
// o HUD de verdade é o FlashUI (atributos aPosition/aTexCoord); os "input.position" são passes do motor (névoa,
// resolve, sombras) que já cobrem a tela larga
static bool flash_ui(uint32_t prog) {
    static std::unordered_map<uint32_t, bool> cache;
    auto it = cache.find(prog);
    if (it != cache.end()) return it->second;
    bool r = false;
    const uint32_t np = rd32(prog + 0x24);
    for (uint32_t i = 0; i < np; i++) {
        const uint32_t p = gxp_param(prog, i);
        if ((*ptr<uint8_t>(p + 4) & 15) == 0 && !std::strcmp(gstr(p + rd32(p)), "aPosition")) r = true;
    }
    return cache[prog] = r;
}
static void squeeze_text(gvk::Draw &d, uint32_t prog, std::vector<uint8_t> &copy) {
    static const bool off = getenv("VITART_TEXTO_ESTICADO") != nullptr;
    if (off || !d.target_w || !d.target_h || !d.vertex_count || !d.index_data) return;
    const float s = (4.f / 3.f) / ((float)d.target_w / (float)d.target_h);
    if (s > 0.99f) return; // alvo 4:3 (ou mais estreito): nada esticado
    const int pos = ui_pos_attr(prog);
    if (pos < 0) return;
    if (squeeze_text_lines(d, pos, s, copy)) g_text_draws++;
}

// Ultrawide (gvk::aspect_widen): nos alvos de tela, a projeção dos shaders 3D ganha campo de visão na largura (a linha
// x de g_Projection / g_ViewProjection dividida por W, numa cópia dos uniforms) e o HUD encolhe de volta, preso ao
// lado em que está (squeeze_hud_x). O guest continua desenhando nos 720x408 dele; o host é W vezes mais largo.
static uint64_t g_uw_proj = 0, g_uw_hud = 0;
static HudGrupos g_hud2d, g_hud3d; // caixas do HUD por quadro: o lado é o da linha/painel, não o de cada desenho
static bool alvo_de_tela_g(uint32_t w, uint32_t h) { return h && w * 100 >= h * 170 && w * 100 <= h * 182; }
// HUD 3D (o do GoW1 é geometria com g_Projection presa à câmera, ~14 unidades à frente): os vértices vão para a tela
// na CPU com g_Transforms[0] e a projeção original. Peça perto da câmera, sem gravar profundidade e que não cobre a tela
// = HUD; devolve o lado (-1 borda esquerda, 1 direita, 0 centro) ou 2 se não é HUD.
static int ancora_hud_3d(const gvk::Draw &d, uint32_t vprog, uint32_t vuniform, uint32_t words, const pbr::VertexInfo &vi,
                         const float *P, const int *xr, const int *wr, const int *yr) {
    if (d.depth_write || !d.vertex_count || d.vertex_count > 4096) return 2;
    int loc = -1, k = 0;
    const uint32_t np = rd32(vprog + 0x24);
    for (uint32_t i = 0; i < np; i++) {
        const uint32_t pp = gxp_param(vprog, i);
        if ((*ptr<uint8_t>(pp + 4) & 15) != 0) continue;
        std::string name = gstr(pp + rd32(pp));
        for (char &ch : name) ch = (char)std::tolower((unsigned char)ch);
        if (loc < 0 && name.find("pos") != std::string::npos) loc = k;
        k++;
    }
    if (loc < 0) return 2;
    const float *T = vi.transforms >= 0 && (uint32_t)vi.transforms + 16 <= words ? ptr<float>(vuniform) + vi.transforms : nullptr;
    const uint8_t *base = nullptr;
    uint32_t stride = 0, fmt = 9;
    const float *cpu = nullptr;
    if (d.raw_attrs.empty()) {
        if ((uint32_t)loc >= d.attr_count) return 2;
        cpu = d.attrs + (size_t)loc * d.vertex_count * 4;
    } else {
        const gvk::VertexAttr *a = nullptr;
        for (const auto &x : d.raw_attrs)
            if (x.location == (uint32_t)loc) a = &x;
        if (!a || a->comps < 3) return 2;
        const gvk::VertexStream &st = d.raw_streams[a->stream];
        base = st.data + a->offset, stride = st.stride, fmt = a->fmt;
    }
    float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f, z0 = 1e30f, z1 = -1e30f;
    static const uint32_t dq = getenv("VITART_UI_LOG_QUADRO") ? (uint32_t)atoi(getenv("VITART_UI_LOG_QUADRO")) : 0;
    const bool diag = dq && g_present_frame.load() + 1 >= dq && g_present_frame.load() <= dq + 1;
    for (uint32_t v = 0; v < d.vertex_count; v++) {
        float q[3];
        for (int c = 0; c < 3; c++) q[c] = cpu ? cpu[4 * v + c] : attr_value(base + (size_t)v * stride, fmt, c);
        float e[4] = {q[0], q[1], q[2], 1.f};
        if (T)
            for (int r = 0; r < 3; r++) e[r] = T[r] * q[0] + T[4 + r] * q[1] + T[8 + r] * q[2] + T[12 + r];
        z0 = std::min(z0, e[2]), z1 = std::max(z1, e[2]);
        if (!diag && z1 - z0 > 0.5f) return 2; // não é plana: cenário (sai cedo, isto roda em todo desenho sem profundidade)
        if (!std::isfinite(e[2])) return 2;
        const float cx = P[xr[0]] * e[0] + P[xr[1]] * e[1] + P[xr[2]] * e[2] + P[xr[3]];
        const float cw = P[wr[0]] * e[0] + P[wr[1]] * e[1] + P[wr[2]] * e[2] + P[wr[3]];
        if (!(cw > 1e-4f)) { if (!diag) return 2; continue; }
        x0 = std::min(x0, cx / cw), x1 = std::max(x1, cx / cw);
        const float cy = P[yr[0]] * e[0] + P[yr[1]] * e[1] + P[yr[2]] * e[2] + P[yr[3]];
        y0 = std::min(y0, cy / cw), y1 = std::max(y1, cy / cw);
    }
    if (diag)
        if (FILE *lf = std::fopen("hud3d.log", "a"))
            std::fprintf(lf, "%08x nv %u z %.1f..%.1f x %.2f..%.2f T %d fmt %u P x[%.3f %.3f %.3f %.3f] w[%.3f %.3f %.3f %.3f]%c", vprog,
                         d.vertex_count, z0, z1, x0, x1, T ? 1 : 0, fmt, P[xr[0]], P[xr[1]], P[xr[2]], P[xr[3]], P[wr[0]], P[wr[1]],
                         P[wr[2]], P[wr[3]], 10),
                std::fclose(lf);
    if (x0 > x1 || x1 - x0 >= 1.9f || z1 - z0 > 0.5f) return 2; // HUD = peça plana (sprites expandidos no shader)
    // profundidade do HUD: a mais repetida entre as peças planas do quadro anterior (no GoW1, -1128,3); partículas
    // também são planas, mas cada uma numa profundidade
    // pontuação por profundidade com esquecimento (10% por quadro): o HUD aparece todo quadro na mesma, partículas não
    static uint32_t quadro = UINT32_MAX;
    static std::map<int, float> pontos;
    static float hud_z = NAN;
    if (const uint32_t f = g_present_frame.load(); f != quadro) {
        float melhor = 0;
        float z = NAN;
        for (auto it = pontos.begin(); it != pontos.end();) {
            it->second *= 0.9f;
            if (it->second > melhor) melhor = it->second, z = (float)it->first / 10.f;
            it = it->second < 0.05f ? pontos.erase(it) : std::next(it);
        }
        hud_z = melhor >= 4.f ? z : NAN, quadro = f;
    }
    pontos[(int)std::lround(z0 * 10.f)] += 1.f;
    if (!(std::fabs(z0 - hud_z) < 1.f)) return 2;
    // lado pelo grupo (a linha de texto, o painel) que esta peça formava com as outras no quadro anterior: o GoW1 manda
    // uma letra ou um trecho por desenho
    g_hud3d.quadro(g_present_frame.load());
    float gx0 = x0, gx1 = x1;
    g_hud3d.expandir(gx0, gx1, y0, y1);
    const float c = 0.5f * (gx0 + gx1);
    const int r = (gx0 < -0.02f && gx1 > 0.02f) || std::fabs(c) <= 0.1f ? 0 : c < 0 ? -1 : 1;
    if (diag)
        if (FILE *lf = std::fopen("hud3d.log", "a")) std::fprintf(lf, "  plano z %.1f hud_z %.1f -> %d%c", z0, hud_z, r, 10), std::fclose(lf);
    return r;
}
static uint64_t g_uw_hud3d = 0;

static void ultrawide(gvk::Draw &d, uint32_t vprog, uint32_t vuniform, uint32_t vsize, std::vector<uint8_t> &uni_copy,
                      std::vector<uint8_t> &pos_copy) {
    const float W = gvk::aspect_widen();
    if (static int diag = getenv("VITART_UI_LOG") ? 3000 : 0; diag > 0 && flash_ui(vprog)) {
        static int conta = 0;
        if (++conta % 7 == 0) {
            diag--;
            uint32_t tex = 0;
            for (const auto &t : d.textures) tex = tex ? tex : t.target_addr;
            if (FILE *lf = std::fopen("hud_alvos.log", "a"))
                std::fprintf(lf, "alvo %08x %ux%u, lê alvo %08x, %u vértices, quadro %u\n", d.target_addr, d.target_w, d.target_h, tex,
                             d.vertex_count, g_present_frame.load()),
                    std::fclose(lf);
        }
    }
    if (std::fabs(W - 1.f) < 0.002f || !alvo_de_tela_g(d.target_w, d.target_h)) return;
    const int pos = ui_pos_attr(vprog);
    if (pos >= 0) {
        if (flash_ui(vprog)) {
            g_hud2d.quadro(g_present_frame.load());
            if (squeeze_hud_x(d, pos, 1.f / W, pos_copy, &g_hud2d)) g_uw_hud++;
        }
        return;
    }
    if (!vuniform || !vsize) return;
    const pbr::VertexInfo &vi = pbr_prog(vprog).vi;
    const uint32_t words = vsize / 4;
    int base = -1, idx[4] = {0, 4, 8, 12};
    auto wrow = [](const float *m, int a, int b, int c, int e) {
        const float z = std::fabs(m[c]);
        if (!(z > 1e-6f) || !std::isfinite(z)) return false;
        return std::fabs(m[a]) < 1e-3f * z && std::fabs(m[b]) < 1e-3f * z && std::fabs(m[e]) < 1e-3f * z;
    };
    if (vi.proj >= 0 && (uint32_t)vi.proj + 16 <= words) {
        const float *m = ptr<float>(vuniform) + vi.proj;
        if (wrow(m, 3, 7, 11, 15)) base = vi.proj;                                       // colunas: x = 0, 4, 8, 12
        else if (wrow(m, 12, 13, 14, 15)) base = vi.proj, idx[1] = 1, idx[2] = 2, idx[3] = 3; // linhas: x = 0..3
    } else if (vi.view_proj >= 0 && (uint32_t)vi.view_proj + 16 <= words) {
        base = vi.view_proj; // GoW2: mundo -> clip pronto, em colunas (o mesmo uso do enemy_hp.cpp)
    }
    if (static const uint32_t dq = getenv("VITART_UI_LOG_QUADRO") ? (uint32_t)atoi(getenv("VITART_UI_LOG_QUADRO")) : 0; dq && g_present_frame.load() + 2 >= dq && g_present_frame.load() <= dq + 2) {
        std::string nomes;
        const uint32_t np = rd32(vprog + 0x24);
        for (uint32_t i = 0; i < np; i++) {
            const uint32_t p = gxp_param(vprog, i);
            nomes += std::string(" ") + gstr(p + rd32(p));
        }
        const float *m = ptr<float>(vuniform) + base;
        if (FILE *lf = std::fopen("hud_proj.log", "a"))
            std::fprintf(lf, "proj %08x %u vert prof %u/%d tf %s:%s%c", vprog, d.vertex_count, d.depth_func, (int)d.depth_write,
                         [&] {
                             static char b[160];
                             b[0] = 0;
                             if (vi.transforms >= 0 && (uint32_t)vi.transforms + 16 <= words) {
                                 const float *t = ptr<float>(vuniform) + vi.transforms;
                                 std::snprintf(b, sizeof b, "c(%.1f %.1f %.1f) l(%.1f %.1f %.1f)", t[12], t[13], t[14], t[3], t[7], t[11]);
                             }
                             return b;
                         }(),
                         nomes.c_str(), 10),
                std::fclose(lf);
    }
    if (base < 0) return;
    // HUD 3D preso à borda: x' = x / W + âncora * (1 - 1/W) * w (estreita em volta da borda, não do centro)
    int anc = 0;
    if (base == vi.proj) {
        const int wr_c[4] = {3, 7, 11, 15}, wr_l[4] = {12, 13, 14, 15};
        const int *wr = idx[1] == 4 ? wr_c : wr_l;
        const int yr_c[4] = {1, 5, 9, 13}, yr_l[4] = {4, 5, 6, 7};
        const int a = ancora_hud_3d(d, vprog, vuniform, words, vi, ptr<float>(vuniform) + base, idx, wr, idx[1] == 4 ? yr_c : yr_l);
        if (a != 2) anc = a, g_uw_hud3d++;
    }
    uni_copy.assign(ptr<uint8_t>(vuniform), ptr<uint8_t>(vuniform) + vsize);
    float *m = reinterpret_cast<float *>(uni_copy.data()) + base;
    if (anc) {
        const int wr_c[4] = {3, 7, 11, 15}, wr_l[4] = {12, 13, 14, 15};
        const int *wr = idx[1] == 4 ? wr_c : wr_l;
        for (int i = 0; i < 4; i++) m[idx[i]] = m[idx[i]] / W + (float)anc * (1.f - 1.f / W) * m[wr[i]];
    } else {
        for (int i : idx) m[i] /= W;
    }
    d.vert_uniforms = uni_copy.data();
    g_uw_proj++;
}

static void vk_draw_impl(Context &c, uint32_t prim, uint32_t itype, uint32_t idata, uint32_t icount);
static void vk_draw(Context &c, uint32_t prim, uint32_t itype, uint32_t idata, uint32_t icount) {
    const uint64_t t0 = now_ns();
    vk_draw_impl(c, prim, itype, idata, icount);
    g_t_draw += now_ns() - t0;
}
// Os bindings de textura (set 1) que o SPIR-V de fragmento declara. O jogo deixa texturas antigas presas nas unidades
// que o programa atual não lê (no navio, a tela 0xa521e000 no binding 1 de quase todo desenho, às vezes o próprio
// alvo do desenho). Antes da escrita por binding (gxm_vk) o driver da Qualcomm nem via esses bindings; preenchidos,
// a imagem em uso como alvo ficava também presa como textura e o driver (Adreno 6xx, imagens compactadas em blocos)
// embaralhava a tela em quadrados. Só entram os bindings que o shader amostra. Guardado por SPIR-V.
static uint32_t bindings_amostrados(const std::vector<uint32_t> &spv) {
    static std::mutex m;
    static std::unordered_map<const uint32_t *, uint32_t> cache;
    const std::lock_guard<std::mutex> lock(m);
    if (auto it = cache.find(spv.data()); it != cache.end()) return it->second;
    std::unordered_map<uint32_t, uint32_t> set_of, binding_of;
    bool ok = spv.size() > 5 && spv[0] == 0x07230203;
    for (size_t i = 5; ok && i < spv.size();) {
        const uint32_t n = spv[i] >> 16, op = spv[i] & 0xffff;
        if (!n || i + n > spv.size()) { ok = false; break; }
        if (op == 71 && n >= 4) { // OpDecorate alvo decoração valor
            if (spv[i + 2] == 34) set_of[spv[i + 1]] = spv[i + 3];       // DescriptorSet
            else if (spv[i + 2] == 33) binding_of[spv[i + 1]] = spv[i + 3]; // Binding
        }
        if (op == 54) break; // OpFunction: as decorações ficam antes
        i += n;
    }
    uint32_t mask = 0;
    for (const auto &[id, b] : binding_of) {
        auto st = set_of.find(id);
        if (st != set_of.end() && st->second == 1 && b < 32) mask |= 1u << b;
    }
    if (!ok) mask = 0xffffu; // não deu para ler: todos, como antes
    cache[spv.data()] = mask;
    return mask;
}

static void vk_draw_impl(Context &c, uint32_t prim, uint32_t itype, uint32_t idata, uint32_t icount) {
    std::shared_ptr<VertexProgram> vp;
    std::shared_ptr<FragmentProgram> fp;
    {
        const std::lock_guard<std::mutex> lock(g_gxm_mutex);
        auto v = g_vprogs.find(c.vprog);
        auto f = g_fprogs.find(c.fprog);
        if (v != g_vprogs.end()) vp = v->second;
        if (f != g_fprogs.end()) fp = f->second;
    }
    const uint32_t cs = c.scene.color_surface;
    if (!vp || !fp || !cs || !icount) return;
    const std::lock_guard<std::mutex> lock(g_vk_mutex);
    auto vs = spv_of(vp->program), fs = spv_of(fp->program);
    if (!vs || !fs) {
        g_vk_skipped++;
        if (census()) g_census["sem shader"]++;
        return;
    }
    const uint64_t t_idx0 = now_ns();
    const uint32_t kind = prim >> 26; // 0 triângulos, 3 faixa, 4 leque (linhas e pontos ficam de fora)
    const uint32_t isz = (itype & 0x01000000u) ? 4 : 2;
    // Os índices do jogo vão para a GPU como estão (16 ou 32 bits), com a topologia nativa (lista, faixa,
    // leque); só a faixa de vértices usada é enviada e o deslocamento vira o vertexOffset do desenho.
    if (census()) g_census["primitiva " + std::to_string(kind) + (kind == 0 || kind == 3 || kind == 4 ? "" : " (pulada)")]++;
    if (kind != 0 && kind != 3 && kind != 4) return;
    const uint32_t nidx = kind == 0 ? icount / 3 * 3 : icount;
    if (nidx < 3) return;
    uint32_t maxi = 0, mini = UINT32_MAX;
    if (isz == 4) {
        const uint32_t *ix = ptr<uint32_t>(idata);
        for (uint32_t i = 0; i < nidx; i++) maxi = std::max(maxi, ix[i]), mini = std::min(mini, ix[i]);
    } else {
        const uint16_t *ix = ptr<uint16_t>(idata);
        uint32_t lo = 0xFFFF, hi = 0;
        for (uint32_t i = 0; i < nidx; i++) hi = std::max<uint32_t>(hi, ix[i]), lo = std::min<uint32_t>(lo, ix[i]);
        maxi = hi, mini = lo;
    }
    maxi -= mini;
    if (maxi > (1u << 20)) return;
    const uint32_t nv = maxi + 1;

    const uint64_t t_attr0 = now_ns();
    g_t_idx += t_attr0 - t_idx0;
    // Atributos: location k = k-ésimo parâmetro de entrada (categoria 0), ligado pelo índice de recurso.
    // vetores de rascunho reaproveitados entre desenhos (alocar e soltar a cada desenho pesava no perfil)
    static thread_local std::vector<uint32_t> locs;
    static thread_local std::vector<gvk::VertexStream> raw_streams;
    static thread_local std::vector<gvk::VertexAttr> raw_attrs;
    static thread_local std::vector<float> attrs;
    static thread_local std::vector<gvk::Texture> tex_tls;
    static thread_local std::vector<std::shared_ptr<std::vector<uint8_t>>> keep;
    locs.clear(), raw_streams.clear(), raw_attrs.clear(), keep.clear();
    const uint32_t nparams = rd32(vp->program + 0x24);
    std::vector<std::vector<uint8_t>> realigned; // streams realinhados (realign_streams): valem até o gvk::draw
    for (uint32_t i = 0; i < nparams; i++) {
        const uint32_t p = gxp_param(vp->program, i);
        if ((*ptr<uint8_t>(p + 4) & 15) == 0) locs.push_back(rd32(p + 12));
    }
    // Caminho cru: os streams vão como estão e a GPU converte (formatos nativos de vértice). Só se cada
    // location tem atributo com formato suportado; senão, conversão para vec4 na CPU como antes.
    {
        static const bool no_raw = getenv("VITART_VK_CPU_ATTRS") != nullptr;
        bool ok = !no_raw && !locs.empty();
        int binding_of[16];
        uint32_t end_of[16] = {};
        static thread_local std::vector<uint8_t> alargar;
        alargar.clear();
        std::fill(std::begin(binding_of), std::end(binding_of), -1);
        for (size_t k = 0; ok && k < locs.size(); k++) {
            bool found = false;
            for (uint32_t a = 0; a < vp->attr_count; a++) {
                const uint8_t *d = &vp->attributes[8 * a];
                const uint32_t st = d[0] | (d[1] << 8), off = d[2] | (d[3] << 8), fmt = d[4], comps = d[5], reg = d[6] | (d[7] << 8);
                if (reg != locs[k] || st >= 16 || !c.streams[st]) continue;
                uint32_t nc = comps < 4 ? comps : 4;
                uint8_t alarga = 0;
                static const bool forca3 = getenv("VITART_VK_FORCE_EXPAND3") != nullptr; // teste do alargar numa GPU que lê 3
                if (!gvk::vertex_format_ok(fmt, nc) || (forca3 && nc == 3 && fmt != 9)) {
                    static const bool sem_alargar = getenv("VITART_VK_NO_EXPAND3") != nullptr;
                    if (sem_alargar) break;
                    if (nc == 3 && gvk::vertex_format_ok(fmt, 4)) alarga = 1; // vai como 4, o quarto = 1 (realign_streams)
                    else if (fmt != 9 && gvk::vertex_format_ok(9, nc))
                        // formato que a GPU não lê como vértice (os USCALED/SSCALED, opcionais no Vulkan, não existem no
                        // driver da Qualcomm): só este atributo vira float, o resto do desenho segue cru
                        alarga = (uint8_t)(0x10 | fmt);
                    else break;
                    static uint32_t visto = 0; // um aviso por formato: o log diz o que esta GPU não tem
                    const uint32_t bit = 1u << (fmt * 4 + nc - 1 > 31 ? 31 : fmt * 4 + nc - 1);
                    if (!(visto & bit)) {
                        visto |= bit;
                        logf("vitart: formato de vértice %u x%u sem suporte na GPU: %s", fmt, nc,
                             alarga == 1 ? "vai com 4 componentes" : "este atributo vira float (o resto segue cru)");
                    }
                }
                if (binding_of[st] < 0) {
                    binding_of[st] = (int)raw_streams.size();
                    gvk::VertexStream vs_;
                    vs_.stride = *reinterpret_cast<const uint16_t *>(&vp->streams[4 * st]);
                    vs_.data = ptr<uint8_t>(c.streams[st] + mini * vs_.stride);
                    raw_streams.push_back(vs_);
                }
                end_of[st] = std::max(end_of[st], off + attr_size(fmt) * (alarga == 1 ? 3 : nc));
                gvk::VertexAttr va;
                va.location = (uint32_t)k, va.stream = (uint32_t)binding_of[st], va.offset = off;
                va.fmt = alarga & 0x10 ? 9u : fmt;          // convertido: float no layout novo
                va.comps = alarga == 1 ? 4 : nc;
                raw_attrs.push_back(va);
                alargar.push_back(alarga);
                found = true;
                break;
            }
            ok = found;
        }
        if (ok) {
            for (uint32_t st = 0; st < 16; st++)
                if (binding_of[st] >= 0) {
                    gvk::VertexStream &vs_ = raw_streams[binding_of[st]];
                    vs_.size = (nv - 1) * vs_.stride + end_of[st];
                }
            realign_streams(raw_streams, raw_attrs, nv, realigned, &alargar);
            static bool avisou = false;
            if (!avisou && std::find(alargar.begin(), alargar.end(), (uint8_t)1) != alargar.end()) {
                avisou = true;
                logf("vitart: atributos de 3 componentes sem suporte na GPU vão com 4 (sem a conversão em float na CPU)");
            }
        } else {
            raw_streams.clear(), raw_attrs.clear();
        }
    }
    attrs.assign(raw_attrs.empty() ? locs.size() * nv * 4 : 0, 0.0f);
    for (size_t k = 0; raw_attrs.empty() && k < locs.size(); k++)
        for (uint32_t a = 0; a < vp->attr_count; a++) {
            const uint8_t *d = &vp->attributes[8 * a];
            const uint32_t st = d[0] | (d[1] << 8), off = d[2] | (d[3] << 8), fmt = d[4], comps = d[5], reg = d[6] | (d[7] << 8);
            if (reg != locs[k] || st >= 16 || !c.streams[st]) continue;
            const uint32_t stride = *reinterpret_cast<const uint16_t *>(&vp->streams[4 * st]);
            const uint8_t *base = ptr<uint8_t>(c.streams[st] + mini * stride + off);
            float *dst = &attrs[k * nv * 4];
            const uint32_t nc = comps < 4 ? comps : 4;
            // o que falta do vec4 sai (0, 0, 0, 1), como o Vulkan faz no caminho cru (a AMD e o D3D11 passam por
            // aqui com os formatos de 3 componentes de 8/16 bits, e w = 0 jogava a posição para o infinito)
            if (nc < 4)
                for (uint32_t v = 0; v < nv; v++) dst[4 * v + 3] = 1.0f;
            if (fmt == 9) { // float: cópia direta
                for (uint32_t v = 0; v < nv; v++) std::memcpy(dst + 4 * v, base + (size_t)v * stride, 4 * nc);
            } else {
                for (uint32_t v = 0; v < nv; v++)
                    for (uint32_t ch = 0; ch < nc; ch++) dst[4 * v + ch] = attr_value(base + (size_t)v * stride, fmt, ch);
            }
            break;
        }

    const uint64_t t_tex0 = now_ns();
    g_t_attr += t_tex0 - t_attr0;
    gvk::Draw d;
    d.textures.swap(tex_tls), d.textures.clear();
    d.prim = kind;
    d.cull = c.cull;
    d.has_blend = fp->blend.size() == 4;
    d.blend = d.has_blend ? *reinterpret_cast<const uint32_t *>(fp->blend.data()) : 0;
    d.depth_func = (c.depth_func >> 22) & 7;
    d.depth_write = c.depth_write == 0;
    std::memcpy(d.vps, c.viewport_s, sizeof d.vps);
    d.target_w = rd32(cs + 8), d.target_h = rd32(cs + 12), d.target_addr = rd32(cs + 20);
    d.depth_addr = c.scene.depth_surface ? rd32(c.scene.depth_surface + 8) : 0;
    if (getenv("VITART_VPLOG") && d.depth_func != 7) {
        static uint32_t last = 0;
        if (g_present_frame.load() - last >= 300) {
            last = g_present_frame.load();
            logf("vitart: viewport z: desl %.4f escala %.4f, função %u escrita %d, alvo 0x%08x, prof 0x%08x", d.vps[4], d.vps[5],
                 d.depth_func, (int)d.depth_write, d.target_addr, d.depth_addr);
        }
    }
    // Stencil só existe se a superfície tem o plano S8 (formato com S8 ou ponteiro de stencil).
    if (c.scene.depth_surface) {
        const uint32_t fmt = rd32(c.scene.depth_surface);
        d.stencil = fmt == 0x00022000u || fmt == 0x00066000u || fmt == 0x000EE000u || fmt == 0x01266000u ||
                    rd32(c.scene.depth_surface + 12) != 0;
    }
    d.front = c.stencil_front;
    d.back = c.two_sided ? c.stencil_back : c.stencil_front;
    d.vertex_count = nv;
    d.attr_count = (uint32_t)locs.size();
    d.attrs = attrs.data();
    d.raw_streams.swap(raw_streams);
    d.raw_attrs.swap(raw_attrs);
    d.index_data = ptr<void>(idata);
    d.index_size = isz;
    d.vertex_offset = -(int32_t)mini;
    d.topology = kind == 3 ? 1 : kind == 4 ? 2 : 0;
    d.index_count = nidx;
    const uint32_t vsize = rd32(vp->program + 0x64) * 4, fsize = rd32(fp->program + 0x64) * 4;
    if (c.vuniform && vsize) d.vert_uniforms = ptr<uint8_t>(c.vuniform), d.vert_uniforms_size = vsize;
    if (c.funiform && fsize) d.frag_uniforms = ptr<uint8_t>(c.funiform), d.frag_uniforms_size = fsize;
    d.vs = vs->data(), d.vs_size = (uint32_t)vs->size() * 4;
    d.fs = fs->data(), d.fs_size = (uint32_t)fs->size() * 4;
    const PbrProgInfo &pinfo_f = pbr_prog(fp->program);
    bool font_draw = false;    // amostra o atlas da fonte: é texto da interface
    int diffuse_idx = -1;      // posição da textura difusa em d.textures (só textura comum, não alvo)
    uint64_t diffuse_key = 0;  // material PBR dela
    const uint32_t usadas = bindings_amostrados(*fs);
    for (uint32_t i = 0; i < 16; i++) {
        if (!c.textures[i] || !(usadas >> i & 1)) continue; // só os bindings que o shader lê (bindings_amostrados)
        std::array<uint32_t, 4> w;
        std::memcpy(w.data(), ptr<uint32_t>(c.textures[i]), 16);
        const gxmtex::Info info = gxmtex::describe(w.data());
        if (census()) g_census["textura tipo " + std::to_string(info.type) + " base " + std::to_string(info.base >> 24)]++;
        gvk::Texture t;
        t.binding = i;
        // Palavra 0: endereçamento v em 3..5, u em 6..8, filtro de minificação em 10..11, de magnificação em 12..13.
        t.addr_v = (uint8_t)((w[0] >> 3) & 7), t.addr_u = (uint8_t)((w[0] >> 6) & 7);
        t.min = (uint8_t)((w[0] >> 10) & 3), t.mag = (uint8_t)((w[0] >> 12) & 3);
        // mip_filter no bit 9, número de níveis em 17..20, lod bias em 21..26.
        t.mip_filter = (uint8_t)((w[0] >> 9) & 1), t.mip_count = (uint8_t)((w[0] >> 17) & 15);
        t.lod_bias = (uint8_t)((w[0] >> 21) & 63);
        // Linear com passo (tipo 6, o vídeo Bink): nesses bits da palavra 0 fica o passo da linha (gxmtex::describe), não
        // filtro de minificação, mipmaps nem lod bias. Lidos como se fossem, o vídeo ia com 6 a 11 níveis de mipmap
        // gerados a cada quadro e bias de -3,9; no driver da Qualcomm (Adreno 6xx sem Turnip) a cena saía verde.
        // Textura com passo não tem mipmaps no GXM: um nível, e a minificação segue a magnificação.
        if (info.type == 6) t.min = t.mag, t.mip_filter = 0, t.mip_count = 0, t.lod_bias = 31;
        t.width = info.width, t.height = info.height;
        if (gvk::is_target(info.data)) {
            t.target_addr = info.data;
        } else if (gvk::is_depth(info.data)) {
            t.target_addr = info.data, t.depth = true;
        } else {
            TexEntry &e = g_texcache[w];
            const uint32_t frame = g_present_frame.load();
            if (e.checked != frame) {
                e.checked = frame;
                const size_t n = gxmtex::data_size(info);
                const uint8_t *pal = info.base == 0x95000000u ? ptr<uint8_t>(info.palette) : nullptr;
                // amostras a cada quadro; todos os bytes a cada 16 quadros (fase pelo endereço: não caem juntas)
                const uint64_t q = n ? quick_hash(w.data(), ptr<uint8_t>(info.data), n, pal) : 0;
                // a textura que não muda (4 conferências completas iguais seguidas, quase todas as de uma fase) é
                // conferida inteira a cada 64 quadros: as amostras de todo quadro ainda pegam uma troca (q != qhash)
                const uint32_t passo = e.calma >= 4 ? 63 : 15;
                const bool full = !e.px || q != e.qhash || ((frame + (info.data >> 8)) & passo) == 0;
                uint64_t h = e.hash;
                if (full) {
                    h = content_hash(reinterpret_cast<const uint8_t *>(w.data()), 16, 1469598103934665603ull);
                    if (n) h = content_hash(ptr<uint8_t>(info.data), n, h);
                    if (pal) h = content_hash(pal, 1024, h);
                    if (e.px) e.calma = h == e.hash ? (uint8_t)std::min(255, e.calma + 1) : 0;
                }
                e.qhash = q;
                const int mode = input_icon_mode();
                if (!e.px || h != e.hash || (e.kbm_alt && e.icon_mode != mode)) {
                    auto px = std::make_shared<std::vector<uint8_t>>();
                    const bool ok = n && gxmtex::decode(ptr<uint8_t>(0), info, *px);
                    e.rw = e.rh = 0, e.tp_key = 0, e.kbm_used = false, e.icon_mode = mode;
                    if (ok) texdump(info, n, *px);
                    if (static const bool tl = getenv("VITART_TEXLOG") != nullptr; tl) { // diagnóstico: cada textura decodificada
                        static std::set<uint64_t> seen;
                        const uint32_t wh[2] = {info.width, info.height};
                        uint64_t key = fnv64(ptr<uint8_t>(info.data), std::min<size_t>(4096, n), fnv64(reinterpret_cast<const uint8_t *>(wh), 8));
                        if (info.base == 0x95000000u && info.palette) key = fnv64(ptr<uint8_t>(info.palette), 1024, key);
                        if (seen.insert(key).second)
                            logf("vitart: textura %016llx %ux%u base 0x%08x tipo %u ok %d n %zu", (unsigned long long)key, info.width,
                                 info.height, info.base, info.type, (int)ok, n);
                    }
                    const uint64_t kk0 = ok ? texkbm_key(info, n, kPs5Salt) : 0, kk1 = ok ? texkbm_key(info, n, kKbmSalt) : 0,
                                   kk2 = ok ? texkbm_key(info, n, kXboxSalt) : 0, kk3 = ok ? texkbm_key(info, n, kSwitchSalt) : 0;
                    const uint64_t kk = mode == 1 ? kk1 : mode == 2 ? kk2 : mode == 3 ? kk3 : kk0;
                    e.kbm_alt = kk0 || kk1 || kk2 || kk3;
                    if (ok) {
                        const uint32_t wh[2] = {info.width, info.height};
                        uint64_t fk = fnv64(ptr<uint8_t>(info.data), std::min<size_t>(4096, n), fnv64(reinterpret_cast<const uint8_t *>(wh), 8));
                        if (info.base == 0x95000000u && info.palette) fk = fnv64(ptr<uint8_t>(info.palette), 1024, fk);
                        e.font = fk == kFontKey;
                    }
                    if (kk) texpack_start(kk, px, info.width, info.height), e.tp_key = kk; // ícones de teclado/mouse ou de Xbox
                    else if (ok)
                        if (const uint64_t k = texpack_key(info, n)) texpack_start(k, px, info.width, info.height), e.tp_key = k; // HD em segundo plano
                    e.mat_key = ok ? pbr::key_for(ptr<uint8_t>(info.data), n, info.width, info.height,
                                                  info.base == 0x95000000u && info.palette ? ptr<uint8_t>(info.palette) : nullptr)
                                   : 0;
                    if (!ok) {
                        px.reset();
                        if (census()) {
                            char k[64];
                            std::snprintf(k, sizeof k, "textura sem decodificador: base 0x%08x tipo %u", info.base, info.type);
                            g_census[k]++;
                        }
                    }
                    if (e.px && h != e.hash && e.trocas < 255) e.trocas++;
                    e.px = px;
                    e.hash = h;
                }
            }
            if (e.tp_key && e.px) {
                uint32_t rw = 0, rh = 0;
                bool finished = false;
                if (auto hd = texpack_take(e.tp_key, info, *e.px, rw, rh, finished))
                    e.px = hd, e.rw = rw, e.rh = rh, e.kbm_used = g_texkbm.count(e.tp_key) != 0;
                if (finished) e.tp_key = 0;
            }
            if (!e.px) continue;
            if ((int)i == pinfo_f.diffuse) diffuse_idx = (int)d.textures.size(), diffuse_key = e.mat_key;
            font_draw |= e.font;
            keep.push_back(e.px);
            t.rgba = e.px->data();
            t.key = (e.kbm_used ? e.hash ^ (e.icon_mode == 3 ? kSwitchSalt : e.icon_mode == 2 ? kXboxSalt : e.icon_mode == 1 ? kKbmSalt : kPs5Salt) : e.rw ? e.hash ^ 0x9E3779B97F4A7C15ull : e.hash) | 1; // HD do pack é outra textura na GPU
            // a partir da 2ª troca de conteúdo, a imagem da GPU é reaproveitada (só a textura original: HD e ícones
            // têm chave própria). Sem isso o vídeo criava 3 imagens por quadro (~3 MB), que só saíam 128 quadros
            // depois: ~400 MB numa cena, e no celular com pouca memória a alocação falhava e o vídeo ficava verde.
            if (e.trocas >= 2 && !e.rw && !e.kbm_used)
                t.slot = ((uint64_t)info.data << 32 | (uint64_t)(info.width & 0xFFFF) << 16 | (info.height & 0xFFFF)) | 1;
            if (e.rw) {
                // HD do pack: tamanho do PNG e cadeia de mipmaps completa (sem cintilar de longe).
                t.width = e.rw, t.height = e.rh;
                uint32_t levels = 0;
                while ((std::max(e.rw, e.rh) >> (levels + 1)) > 0) levels++;
                t.mip_count = (uint8_t)std::min<uint32_t>(levels, 15), t.mip_filter = 1;
            }
        }
        d.textures.push_back(t);
    }
    // Vídeo começando (memória nova do Bink, ainda sem quadro decodificado): planos de cor todos zero viram verde na conta
    // YUV -> RGB. Com os dois planos de cor (bindings 1 e 2, U8 com passo) ainda zerados, eles entram como cor neutra
    // (128): a passagem de um vídeo para o outro fica preta, não verde.
    if (d.textures.size() == 3) {
        const gvk::Texture *cor[2] = {};
        for (const gvk::Texture &t : d.textures)
            if (t.binding == 1 || t.binding == 2) cor[t.binding - 1] = &t;
        auto zerado = [&](const gvk::Texture *t) {
            if (!t || t->target_addr || !c.textures[t->binding]) return false;
            const gxmtex::Info inf = gxmtex::describe(ptr<uint32_t>(c.textures[t->binding]));
            if (inf.type != 6 || inf.base != 0 || !inf.data || !inf.stride || inf.width > 2048 || inf.height > 2048) return false;
            const uint8_t *p = ptr<uint8_t>(inf.data);
            const size_t n = (size_t)inf.stride * (inf.height - 1) + inf.width;
            for (size_t k = 0; k < n; k++)
                if (p[k]) return false;
            return true;
        };
        if (cor[0] && cor[1] && zerado(cor[0]) && zerado(cor[1])) {
            static std::mutex m;
            static std::unordered_map<uint64_t, std::unique_ptr<std::vector<uint8_t>>> neutros; // nunca liberados
            for (gvk::Texture &t : d.textures) {
                if (t.binding == 0) continue;
                const uint64_t k = 0x4e45555452000000ull ^ ((uint64_t)t.width << 16 | t.height);
                const std::lock_guard<std::mutex> lock(m);
                auto &v = neutros[k];
                if (!v) {
                    v = std::make_unique<std::vector<uint8_t>>((size_t)t.width * t.height * 4, (uint8_t)128);
                    for (size_t q = 3; q < v->size(); q += 4) (*v)[q] = 255;
                }
                t.rgba = v->data(), t.key = k, t.slot = 0;
            }
        }
    }
    // Diagnóstico das passagens entre vídeos (fork drxok): média e % de zeros de cada plano (Y, Cr, Cb) dos desenhos de
    // vídeo, no log quando o endereço ou o conteúdo mudam de faixa (até 400 linhas).
    if (d.textures.size() == 3) {
        static int linhas = 0;
        static std::string ultimo;
        bool todos = true;
        char buf[3][96];
        for (int b = 0; b < 3 && todos; b++) {
            const gvk::Texture *t = nullptr;
            for (const gvk::Texture &x : d.textures)
                if ((int)x.binding == b) t = &x;
            const gxmtex::Info inf = t && c.textures[b] ? gxmtex::describe(ptr<uint32_t>(c.textures[b])) : gxmtex::Info{};
            if (!t || inf.type != 6 || inf.base != 0 || !inf.data || !inf.stride) { todos = false; break; }
            const uint8_t *p = ptr<uint8_t>(inf.data);
            uint64_t soma = 0, zeros = 0, n = 0;
            for (uint32_t y = 0; y < inf.height; y += 3)
                for (uint32_t x = 0; x < inf.width; x += 5, n++) {
                    const uint8_t v = p[(size_t)y * inf.stride + x];
                    soma += v, zeros += v == 0;
                }
            std::snprintf(buf[b], sizeof buf[b], "%c 0x%08x média %3u zeros %3u%%", "YRB"[b], inf.data, (unsigned)(soma / n),
                          (unsigned)(zeros * 100 / n));
        }
        if (todos && linhas < 400) {
            // faixa: média/16 e zeros/10 de cada plano
            std::string chave;
            for (int b = 0; b < 3; b++) {
                unsigned a = 0, m = 0, z = 0;
                std::sscanf(buf[b] + 2, "0x%x média %u zeros %u", &a, &m, &z);
                chave += std::to_string(a) + ":" + std::to_string(m / 16) + ":" + std::to_string(z / 10) + " ";
            }
            if (chave != ultimo) {
                ultimo = chave, linhas++;
                logf("passagem: quadro %llu | %s | %s | %s", (unsigned long long)g_frames.load(), buf[0], buf[1], buf[2]);
            }
        }
    }
    // Diagnóstico dos blocos (fork drxok): cada programa de fragmento que usa textura além do binding 0, uma vez, com o
    // que cada binding lê. VITART_PULAR_FP=0x...,0x... pula os desenhos desses programas (para achar o culpado).
    {
        bool extra = false;
        for (const gvk::Texture &t : d.textures) extra |= t.binding > 0;
        static std::set<uint32_t> fp_vistos;
        if (extra && fp_vistos.size() < 80 && fp_vistos.insert(fp->program).second) {
            std::string desc;
            for (const gvk::Texture &t : d.textures) {
                char b[160];
                const gxmtex::Info inf = gxmtex::describe(ptr<uint32_t>(c.textures[t.binding]));
                std::snprintf(b, sizeof b, " [b%u %ux%u %s0x%08x tipo %u base 0x%08x swz %u u%u v%u mag%u]", t.binding, t.width, t.height,
                              t.depth ? "prof " : t.target_addr ? "alvo " : "", t.target_addr ? t.target_addr : inf.data, inf.type, inf.base,
                              inf.swizzle, t.addr_u, t.addr_v, t.mag);
                desc += b;
            }
            logf("multitex: fp 0x%08x vp 0x%08x prim %u %u vért, blend %d 0x%08x, alvo 0x%08x %ux%u:%s", fp->program, vp->program, d.prim, nv,
                 (int)d.has_blend, d.blend, d.target_addr, d.target_w, d.target_h, desc.c_str());
        }
        static const std::set<uint32_t> pular = [] {
            std::set<uint32_t> r;
            if (const char *e = getenv("VITART_PULAR_FP"))
                for (const char *q = e; *q;) {
                    char *fim;
                    const unsigned long v = std::strtoul(q, &fim, 0);
                    if (fim == q) break;
                    r.insert((uint32_t)v);
                    q = *fim ? fim + 1 : fim;
                }
            return r;
        }();
        if (!pular.empty() && pular.count(fp->program)) {
            d.raw_streams.swap(raw_streams), d.raw_attrs.swap(raw_attrs), d.textures.swap(tex_tls);
            keep.clear();
            return;
        }
    }
    // Diagnóstico do vídeo verde (fork drxok): nos primeiros desenhos com textura de vídeo (Texture::slot), o log leva
    // os descritores das texturas, os vértices e e os uniforms.
    if (static int diag_left = 6; diag_left > 0) {
        bool video = false;
        for (const gvk::Texture &t : d.textures) video |= t.slot != 0;
        if (video) {
            diag_left--;
            logf("videodiag: desenho prim %u, %u vértices, %u índices, vp 0x%08x fp 0x%08x, vs %u B fs %u B, blend %d 0x%08x, alvo 0x%08x %ux%u",
                 d.prim, nv, d.index_count, vp->program, fp->program, d.vs_size, d.fs_size, (int)d.has_blend, d.blend, d.target_addr,
                 d.target_w, d.target_h);
            for (uint32_t i = 0; i < 16; i++) {
                if (!c.textures[i]) continue;
                const uint32_t *w = ptr<uint32_t>(c.textures[i]);
                const gxmtex::Info inf = gxmtex::describe(w);
                logf("videodiag:  tex %u: palavras %08x %08x %08x %08x, %ux%u tipo %u base 0x%08x swz %u dados 0x%08x stride %u", i, w[0], w[1],
                     w[2], w[3], inf.width, inf.height, inf.type, inf.base, inf.swizzle, inf.data, inf.stride);
            }
            for (const gvk::Texture &t : d.textures) {
                uint32_t px0 = 0;
                if (t.rgba) std::memcpy(&px0, t.rgba + ((size_t)(t.height / 2) * t.width + t.width / 2) * 4, 4);
                logf("videodiag:  binding %u: %ux%u alvo 0x%08x slot %d mag %u min %u u %u v %u mips %u mipf %u bias %u, pixel do meio %08x",
                     t.binding, t.width, t.height, t.target_addr, (int)(t.slot != 0), t.mag, t.min, t.addr_u, t.addr_v, t.mip_count,
                     t.mip_filter, t.lod_bias, px0);
            }
            for (const gvk::VertexAttr &a : d.raw_attrs) {
                const gvk::VertexStream &s = d.raw_streams[a.stream];
                std::string vals;
                for (uint32_t v = 0; v < std::min<uint32_t>(nv, 4); v++) {
                    char b[96];
                    const uint8_t *p = s.data + (size_t)v * s.stride + a.offset;
                    if (a.fmt == 9) {
                        float f[4] = {};
                        std::memcpy(f, p, 4 * std::min<uint32_t>(a.comps, 4));
                        std::snprintf(b, sizeof b, " (%g %g %g %g)", f[0], f[1], f[2], f[3]);
                    } else {
                        std::snprintf(b, sizeof b, " [%02x%02x%02x%02x%02x%02x%02x%02x]", p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
                    }
                    vals += b;
                }
                logf("videodiag:  atributo loc %u stream %u desl %u fmt %u x%u stride %u:%s", a.location, a.stream, a.offset, a.fmt, a.comps,
                     s.stride, vals.c_str());
            }
            if (d.raw_attrs.empty())
                for (size_t k = 0; k < locs.size(); k++) {
                    std::string vals;
                    for (uint32_t v = 0; v < std::min<uint32_t>(nv, 4); v++) {
                        char b[96];
                        const float *f = d.attrs + (k * nv + v) * 4;
                        std::snprintf(b, sizeof b, " (%g %g %g %g)", f[0], f[1], f[2], f[3]);
                        vals += b;
                    }
                    logf("videodiag:  atributo (CPU) loc %zu:%s", k, vals.c_str());
                }
            for (int u = 0; u < 2; u++) {
                const uint8_t *ub = u ? d.frag_uniforms : d.vert_uniforms;
                const uint32_t n = std::min<uint32_t>(u ? d.frag_uniforms_size : d.vert_uniforms_size, 128) / 4;
                std::string vals;
                for (uint32_t k = 0; ub && k < n; k++) {
                    float f;
                    std::memcpy(&f, ub + 4 * k, 4);
                    char b[32];
                    std::snprintf(b, sizeof b, " %g", f);
                    vals += b;
                }
                logf("videodiag:  uniforms %s (%u B):%s", u ? "fragmento" : "vértice", u ? d.frag_uniforms_size : d.vert_uniforms_size,
                     vals.c_str());
            }
        }
    }
    if (c.vuniform) { // a última projeção de perspectiva, pro jogo projetar coisas na tela (last_projection)
        static const bool tf_diag = getenv("VITART_ENEMYLOG") != nullptr; // só no diagnóstico: custa por desenho
        if (const int ti = pbr_prog(vp->program).vi.transforms; tf_diag && ti >= 0 && (uint32_t)ti + 16 <= vsize / 4) {
            // g_Transforms[0] de cada desenho, contados por quadro (o mais repetido tende a ser a vista)
            std::lock_guard<std::mutex> lk(g_proj_lock);
            const uint32_t fr = g_present_frame.load();
            if (fr != g_tf_frame) g_tf_last.swap(g_tf_cur), g_tf_cur.clear(), g_tf_frame = fr;
            std::array<float, 16> m;
            std::memcpy(m.data(), ptr<float>(c.vuniform) + ti, sizeof(float) * 16);
            bool seen = false;
            for (auto &e : g_tf_cur)
                if (e.first == m) e.second++, seen = true;
            if (!seen && g_tf_cur.size() < 256) g_tf_cur.push_back({m, 1});
        }
        const int vpi = pbr_prog(vp->program).vi.view_proj;
        if (vpi >= 0 && (uint32_t)vpi + 16 <= vsize / 4) { // mundo -> clip pronto (g_ViewProjection)
            std::lock_guard<std::mutex> lk(g_proj_lock);
            std::memcpy(g_last_vp, ptr<float>(c.vuniform) + vpi, sizeof g_last_vp);
            g_vp_frame = g_present_frame.load();
        }
        float cm[16];
        if (pbr::projection(pbr_prog(vp->program).vi, ptr<float>(c.vuniform), vsize / 4, cm)) {
            std::lock_guard<std::mutex> lk(g_proj_lock);
            std::memcpy(g_last_proj, cm, sizeof cm);
            g_proj_ok = true;
        }
    }
    if (c.vuniform && pbr::config().post)
        d.view_inv_ok = pbr::inv_projection(pbr_prog(vp->program).vi, ptr<float>(c.vuniform), vsize / 4, d.view_inv);
    // PBR: troca o fragmento pela variante PBR quando a textura difusa tem material, o vértice tem
    // projeção em perspectiva e a superfície é opaca.
    if (diffuse_idx >= 0 && c.vuniform && pbr::enabled() && !g_pbr_ab_off) {
        const uint32_t frame = g_present_frame.load();
        std::shared_ptr<const pbr::Material> mat = pbr::material(diffuse_key, frame);
        if (!mat && pbr::config().all_surfaces) mat = pbr::neutral();
        std::shared_ptr<std::vector<uint32_t>> pfs;
        bool use = false;
        if (!mat) g_pbr_why[0]++;
        else if (!pbr_blend_ok(d)) g_pbr_why[1]++, g_pbr_blends[d.blend]++;
        else if (!(pfs = spv_pbr_of(fp->program))) g_pbr_why[2]++;
        else if (!pbr::params(pbr_prog(vp->program).vi, ptr<float>(c.vuniform), vsize / 4, frame, d.pbr_params)) g_pbr_why[3]++;
        else use = true;
        if (use) {
            d.pbr = true;
            d.fs = pfs->data(), d.fs_size = (uint32_t)pfs->size() * 4;
            const gvk::Texture &dt = d.textures[diffuse_idx];
            for (int k = 0; k < 2; k++) {
                gvk::Texture &m = d.pbr_maps[k];
                const auto &px = k ? mat->orm : mat->normal;
                m = dt; // mesma amostragem (endereçamento e filtro) da difusa
                m.target_addr = 0, m.depth = false;
                m.width = k ? mat->ow : mat->nw, m.height = k ? mat->oh : mat->nh;
                m.rgba = px->data();
                m.key = ((mat->key ^ (k ? 0x4F524D0000000000ull : 0x4E524D0000000000ull)) * 0x9E3779B97F4A7C15ull) | 1;
                m.mip_count = 1, m.mip_filter = 1, m.lod_bias = 31;
                keep.push_back(px);
            }
            g_pbr_draws++;
        }
    }
    std::vector<uint8_t> text_copy; // stream da posição com o texto já estreitado (vale até o gvk::draw)
    if (font_draw) squeeze_text(d, vp->program, text_copy);
    std::vector<uint8_t> uw_uniforms; // ultrawide: uniforms com a projeção mais larga (vale até o gvk::draw)
    ultrawide(d, vp->program, c.vuniform, c.vuniform ? vsize : 0, uw_uniforms, text_copy);
    const uint64_t tg = now_ns();
    g_t_tex += tg - t_tex0;
    d.keep.reserve(keep.size() + 2);
    for (auto &k : keep) d.keep.push_back(k);
    d.keep.push_back(vs), d.keep.push_back(d.fs == fs->data() ? fs : nullptr);
    if (d.pbr) d.keep.push_back(spv_pbr_of(fp->program));
    const bool drew = gvk::draw(d);
    g_t_gvk += now_ns() - tg;
    d.raw_streams.swap(raw_streams), d.raw_attrs.swap(raw_attrs), d.textures.swap(tex_tls); // a capacidade volta ao rascunho
    keep.clear();
    if (!drew)
        logf("vitart: desenho Vulkan falhou: %s", gvk::last_error());
    else
        g_vk_draws++;
}

// Travadas: quadro com intervalo > 25 ms (depois do carregamento) vai para o log com o que aconteceu
// nele -- texturas e pipelines novos, tempos de criação --, e a cada 10 s sai um resumo do ritmo.
static void hitch_tick() {
    using clk = std::chrono::steady_clock;
    static clk::time_point last = clk::now(), window = clk::now();
    static gvk::Stats prev{};
    static uint32_t frames = 0, wframes = 0, slow = 0, logged = 0;
    static double worst = 0;
    const auto now = clk::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    const gvk::Stats st = gvk::peek_stats();
    auto d64 = [](uint64_t a, uint64_t b) { return a >= b ? a - b : a; };
    auto d32 = [](uint32_t a, uint32_t b) { return a >= b ? a - b : a; };
    frames++, wframes++;
    if (frames > 300 && ms > 25.0) {
        slow++;
        worst = ms > worst ? ms : worst;
        if (logged++ < 400)
            logf("vitart: travada %.1f ms (quadro %u): texturas novas %u (%.1f ms), pipelines %u (%.1f ms), cópias %u, "
                 "espera GPU %.1f ms",
                 ms, g_present_frame.load(), d32(st.uploads, prev.uploads), d64(st.alloc_ns, prev.alloc_ns) / 1e6,
                 d32(st.pipes, prev.pipes), d64(st.pipe_ns, prev.pipe_ns) / 1e6, d32(st.snapshots, prev.snapshots),
                 d64(st.wait_ns, prev.wait_ns) / 1e6);
    }
    prev = st;
    if (now - window > std::chrono::seconds(10)) {
        if (frames > 300) logf("vitart: ritmo: %u quadros em 10 s, %u acima de 25 ms (pior %.1f ms)", wframes, slow, worst);
        static uint64_t pbr_prev = 0, draws_prev = 0;
        if (g_pbr_draws != pbr_prev)
            logf("vitart: PBR em %llu de %llu desenhos nos últimos 10 s", (unsigned long long)(g_pbr_draws - pbr_prev),
                 (unsigned long long)(g_vk_draws - draws_prev));
        pbr_prev = g_pbr_draws, draws_prev = g_vk_draws;
        logf("vitart: PBR recusado: sem material %llu, blend %llu, sem variante %llu, sem perspectiva %llu",
             (unsigned long long)g_pbr_why[0], (unsigned long long)g_pbr_why[1], (unsigned long long)g_pbr_why[2],
             (unsigned long long)g_pbr_why[3]);
        for (auto &[b, n] : g_pbr_blends)
            if (n > 1000) logf("vitart:   blend recusado 0x%08x: %llu desenhos", b, (unsigned long long)n);
        g_pbr_blends.clear();
        g_pbr_why[0] = g_pbr_why[1] = g_pbr_why[2] = g_pbr_why[3] = 0;
        {
            uint32_t ps[6];
            gvk::post_stats(ps);
            logf("vitart: pós: %u aplicados, sem matriz %u, sem ponto do HUD %u, alvo da tela 0x%08x, último 3D %u, HUD em %u",
                 ps[0], ps[1], ps[2], ps[3], ps[4], ps[5]);
            float fv[4];
            gvk::post_focus_values(fv);
            logf("vitart: pós: foco %.3f, alvo %.3f, profundidade mín %.7f máx %.7f", fv[0], fv[1], fv[2], fv[3]);
        }
        window = now, slow = 0, worst = 0, wframes = 0;
    }
}

void gxm_present(uint32_t fb) {
    if (g_vk != 1) return;
    hitch_tick();
    game_options_tick(); // opções do PC no menu de pausa do jogo (game_options.cpp)
    if (g_texcache_flush.exchange(false)) {
        const std::lock_guard<std::mutex> lock(g_vk_mutex);
        g_texcache.clear(); // tudo é decodificado de novo no próximo uso, com ou sem o pack
        g_texpack_bytes = 0;
        logf("vitart: texturas HD %s", g_texpack_on ? "ligadas" : "desligadas");
    }
    {
        const std::lock_guard<std::mutex> lock(g_vk_mutex);
        pbr::tick(g_present_frame.load()); // pbr.ini ao vivo e mapas parados fora da memória
    }
    if (g_texpack_bytes > texpack_orcamento()) {
        const std::lock_guard<std::mutex> lock(g_vk_mutex);
        const uint32_t now = g_present_frame.load();
        for (auto &[k, e] : g_texcache)
            if (e.rw && e.px && now - e.checked > 300) {
                g_texpack_bytes -= std::min<uint64_t>(g_texpack_bytes, e.px->size());
                e.px.reset();
            }
    }
    enemy_hp_draw(fb); // barras de vida dos inimigos (enemy_hp.cpp), antes da captura e do present
    static uint32_t frame = 0;
    static const uint32_t dump_at = getenv("VITART_VK_DUMP") ? (uint32_t)std::atoi(getenv("VITART_VK_DUMP")) : 0;
    static const bool pbr_ab = getenv("VITART_PBR_AB") != nullptr;
    // a leitura do alvo pode ver um quadro anterior (quadros em voo): o PBR fica desligado por 4 quadros
    // e a captura sem ele é a do último
    static int ab_left = 0;
    // cena remasterizada: o quadro dela vai para a tela no lugar do alvo (e para a captura também)
    const uint8_t *vf = nullptr;
    uint32_t vw = 0, vh = 0;
    const bool vid = video_hd_frame(video_bink_frame(), vf, vw, vh);
    const bool ab_dump = ab_left > 0 && --ab_left == 0;
    if (ab_dump) g_pbr_ab_off = false, gvk::set_post_bypass(false);
    if (++frame == dump_at || ab_dump || (dump_at && frame % (dump_at < 300 ? dump_at : 300) == 0)) {
        if (pbr_ab && !ab_dump) g_pbr_ab_off = true, ab_left = 4, gvk::set_post_bypass(true);
        // Quadro apresentado em PPM (RGB): medir a imagem sem captura de tela.
        std::vector<uint8_t> px;
        uint32_t w, h;
        if (vid) px.assign(vf, vf + (size_t)vw * vh * 4), w = vw, h = vh;
        if (vid || gvk::read_target(fb, px, w, h)) {
            char path[64];
            std::snprintf(path, sizeof path, "vkframe_%05u.ppm", frame);
            if (FILE *f = fopen(path, "wb")) {
                fprintf(f, "P6\n%u %u\n255\n", w, h);
                for (size_t i = 0; i < (size_t)w * h; i++) fwrite(&px[4 * i], 1, 3, f);
                fclose(f);
            }
            logf("vitart: quadro %u apresentado -> %s (%llu desenhos Vulkan, %llu sem shader)", frame, path,
                 (unsigned long long)g_vk_draws, (unsigned long long)g_vk_skipped);
        }
    }
    g_present_frame++;
    if (!gvk::is_target(fb)) {
        static int warned = 0;
        if (warned++ < 3) logf("vitart: apresentar 0x%08x: não é alvo de nenhuma cena", fb);
    }
    const uint64_t tp = now_ns();
    if (vid) gvk::set_video_frame(vf, vw, vh);
    gvk::present(fb);
    g_t_present += now_ns() - tp;
    if (census() && frame % 600 == 0) {
        for (auto &[k, n] : g_census) logf("vitart: censo: %s: %llu", k.c_str(), (unsigned long long)n);
    }
    if (frame % 120 == 0) {
        logf("vitart: tempo por quadro (média de 120): vk_draw %.1f ms (gvk::draw %.1f ms), apresentar %.1f ms",
             g_t_draw.exchange(0) / 120e6, g_t_gvk.exchange(0) / 120e6, g_t_present.exchange(0) / 120e6);
        logf("vitart:   hle por quadro: índices %.1f ms, atributos %.1f ms, estado+texturas %.1f ms",
             g_t_idx.exchange(0) / 120e6, g_t_attr.exchange(0) / 120e6, g_t_tex.exchange(0) / 120e6);
        const gvk::Stats s = gvk::take_stats();
        logf("vitart:   gvk por quadro: espera %.1f ms, GPU %.1f ms, imagens %.1f ms, pipelines %.1f ms, anel %.1f ms, "
             "descritores %.1f ms; %.1f envios, %.1f desenhos, %.1f cópias de alvo, %.1f texturas, %u pipelines novos; "
             "%.1f passadas, %.1f barreiras, %.1f leituras diretas de alvo, %.1f limpezas na passada; apresentação: imagem %.1f ms, anterior %.1f ms, entrega %.1f ms; "
             "anel %.2f MB copiados, %.2f MB reaproveitados",
             s.wait_ns / 120e6, s.gpu_ns / 120e6, s.alloc_ns / 120e6, s.pipe_ns / 120e6, s.ring_ns / 120e6,
             s.desc_ns / 120e6, s.submits / 120.0, s.draws / 120.0, s.snapshots / 120.0, s.uploads / 120.0, s.pipes, s.passes / 120.0, s.barriers / 120.0, s.direct_reads / 120.0, s.clears_in_pass / 120.0,
             s.acquire_ns / 120e6, s.pfence_ns / 120e6, s.qpresent_ns / 120e6, s.ring_bytes / 120e6, s.reused_bytes / 120e6);
    }
    if (gvk::window_closed()) {
        logf("vitart: janela fechada (%llu desenhos Vulkan, %llu sem shader, %llu de texto em 4:3)", (unsigned long long)g_vk_draws,
             (unsigned long long)g_vk_skipped, (unsigned long long)g_text_draws);
        gvk::shutdown();
        std::exit(0);
    }
}

// =============================================================== inicialização
struct DisplayEntry {
    std::vector<uint8_t> data;
};
static uint32_t g_display_cb = 0, g_display_data_size = 0, g_display_max_pending = 2;
static std::mutex g_dq_mutex;
static std::condition_variable g_dq_cv;
static std::deque<DisplayEntry> g_dq;
static uint32_t g_dq_buffer = 0; // cópia dos dados do callback no guest (uma por entrada pendente)

static void display_thread(Thread *t) {
    for (;;) {
        DisplayEntry e;
        {
            std::unique_lock<std::mutex> lock(g_dq_mutex);
            g_dq_cv.wait(lock, [] { return !g_dq.empty(); });
            e = std::move(g_dq.front());
        }
        if (g_display_cb) {
            std::memcpy(ptr<uint8_t>(g_dq_buffer), e.data.data(), e.data.size());
            call_guest(&t->ctx, g_display_cb, { g_dq_buffer });
        }
        {
            const std::lock_guard<std::mutex> lock(g_dq_mutex);
            g_dq.pop_front();
        }
        g_dq_cv.notify_all();
        report_frame();
    }
}

VT_HLE(sceGxmInitialize) {
    const uint32_t p = arg(ctx, 0);
    if (!p) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    g_display_max_pending = rd32(p + 4) ? rd32(p + 4) : 2;
    g_display_cb = rd32(p + 8);
    g_display_data_size = rd32(p + 12);
    g_dq_buffer = new_object(g_display_data_size ? g_display_data_size : 16, "gxm:display-data");
    dump_init();
    spawn_host_thread("SceGxmDisplayQueue", display_thread);
    logf("vitart: sceGxmInitialize: callback 0x%08x, dados %u bytes, até %u pendentes, parameter buffer 0x%x",
        g_display_cb, g_display_data_size, g_display_max_pending, rd32(p + 16));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTerminate) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmMapMemory) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmUnmapMemory) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmMapVertexUsseMemory) {
    if (arg(ctx, 2)) wr32(arg(ctx, 2), arg(ctx, 0));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmMapFragmentUsseMemory) {
    if (arg(ctx, 2)) wr32(arg(ctx, 2), arg(ctx, 0));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmUnmapVertexUsseMemory) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmUnmapFragmentUsseMemory) { ret(ctx, SCE_OK); }

VT_HLE(sceGxmCreateContext) {
    // (const SceGxmContextParams *params, SceGxmContext **context)
    const uint32_t p = arg(ctx, 0);
    if (!p || !arg(ctx, 1)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    auto c = std::make_shared<Context>();
    c->vertex_ring = rd32(p + 16);
    c->vertex_ring_size = rd32(p + 20);
    c->fragment_ring = rd32(p + 24);
    c->fragment_ring_size = rd32(p + 28);
    const uint32_t h = new_object(0x100, "gxm:context");
    {
        const std::lock_guard<std::mutex> lock(g_gxm_mutex);
        g_contexts[h] = c;
    }
    wr32(arg(ctx, 1), h);
    logf("vitart: sceGxmCreateContext -> 0x%08x (anel de vértices 0x%08x+0x%x, de fragmentos 0x%08x+0x%x)", h,
        c->vertex_ring, c->vertex_ring_size, c->fragment_ring, c->fragment_ring_size);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDestroyContext) { ret(ctx, SCE_OK); }

VT_HLE(sceGxmGetRenderTargetMemSize) {
    if (!arg(ctx, 1)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    wr32(arg(ctx, 1), 0x10000);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmCreateRenderTarget) {
    // (const SceGxmRenderTargetParams *params, SceGxmRenderTarget **renderTarget)
    if (!arg(ctx, 1)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    const uint32_t h = new_object(0x40, "gxm:render-target");
    std::memcpy(ptr<uint8_t>(h), ptr<uint8_t>(arg(ctx, 0)), 0x14); // flags, largura/altura, regiões...
    wr32(arg(ctx, 1), h);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDestroyRenderTarget) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmSyncObjectCreate) {
    if (!arg(ctx, 0)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    wr32(arg(ctx, 0), new_object(0x10, "gxm:sync"));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmSyncObjectDestroy) { ret(ctx, SCE_OK); }

// Superfícies: o layout de SceGxmColorSurface é privado do sistema; guardamos os parâmetros nele
// mesmo (o jogo não lê de volta), no nosso formato.
VT_HLE(sceGxmColorSurfaceInit) {
    // (surface, colorFormat, surfaceType, scaleMode, outputRegisterSize, width, height, strideInPixels, data)
    const uint32_t s = arg(ctx, 0);
    if (!s) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    std::memset(ptr<uint8_t>(s), 0, 0x30);
    wr32(s + 0, arg(ctx, 1));  // formato
    wr32(s + 4, arg(ctx, 2));  // tipo (linear/tiled/swizzled)
    wr32(s + 8, arg(ctx, 5));  // largura
    wr32(s + 12, arg(ctx, 6)); // altura
    wr32(s + 16, arg(ctx, 7)); // stride em pixels
    wr32(s + 20, arg(ctx, 8)); // dados
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDepthStencilSurfaceInit) {
    // (surface, depthStencilFormat, surfaceType, strideInSamples, depthData, stencilData)
    const uint32_t s = arg(ctx, 0);
    if (!s) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    std::memset(ptr<uint8_t>(s), 0, 0x18);
    wr32(s + 0, arg(ctx, 1));
    wr32(s + 4, arg(ctx, 3));
    wr32(s + 8, arg(ctx, 4));
    wr32(s + 12, arg(ctx, 5));
    ret(ctx, SCE_OK);
}
static std::set<uint32_t> g_force_load; // superfícies de profundidade com "force load" ligado
VT_HLE(sceGxmDepthStencilSurfaceSetForceLoadMode) {
    const std::lock_guard<std::mutex> lock(g_gxm_mutex);
    if (arg(ctx, 1)) g_force_load.insert(arg(ctx, 0)); else g_force_load.erase(arg(ctx, 0));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDepthStencilSurfaceSetForceStoreMode) { ret(ctx, SCE_OK); }

// ============================================================ shader patcher
VT_HLE(sceGxmShaderPatcherCreate) {
    // (const SceGxmShaderPatcherParams *params, SceGxmShaderPatcher **shaderPatcher)
    if (!arg(ctx, 1)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    wr32(arg(ctx, 1), new_object(0x40, "gxm:shader-patcher"));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmShaderPatcherDestroy) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmShaderPatcherRegisterProgram) {
    // (patcher, const SceGxmProgram *programHeader, SceGxmShaderPatcherId *programId)
    const uint32_t prog = arg(ctx, 1);
    if (!prog || !arg(ctx, 2)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    if (rd32(prog) != 0x00505847u) // "GXP\0"
        logf("vitart: RegisterProgram: 0x%08x não começa com GXP", prog);
    // O jogo registra o mesmo programa várias vezes: um id por programa basta.
    bool fresh = false;
    {
        const std::lock_guard<std::mutex> lock(g_gxm_mutex);
        uint32_t &id = g_id_of_program[prog];
        if (!id) {
            id = new_object(0x10, "gxm:program-id");
            g_program_ids[id] = prog;
            fresh = true;
        }
        wr32(id, prog);
        wr32(arg(ctx, 2), id);
    }
    // SPIR-V carregado no registro (no carregamento da fase, não no 1º desenho); sem cache, o .gxp vai
    // para spv/miss já aqui, então uma passagem pelo boot colhe o conjunto inteiro de shaders.
    if (fresh && vk_on()) {
        const std::lock_guard<std::mutex> lock(g_vk_mutex);
        g_spv.erase(prog); // endereço reaproveitado por outro programa
#ifdef __ANDROID__
        // sem o pacote ainda (primeira abertura, ele está sendo montado): fica para o 1º desenho, em vez de abrir
        // milhares de arquivos aqui e travar o carregamento da fase
        if (g_pacote_pronto)
#endif
            spv_of(prog);
    }
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmShaderPatcherUnregisterProgram) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmShaderPatcherGetProgramFromId) {
    const uint32_t id = arg(ctx, 0);
    ret(ctx, id ? rd32(id) : 0);
}
VT_HLE(sceGxmShaderPatcherCreateVertexProgram) {
    // (patcher, programId, attributes, attributeCount, streams, streamCount, SceGxmVertexProgram **out)
    const uint32_t id = arg(ctx, 1), out = arg(ctx, 6);
    if (!id || !out) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    // Como o patcher real: a mesma combinação devolve o mesmo programa (o jogo pede a cada uso, então
    // a chave é montada direto da memória do guest e o objeto só é criado na falta).
    const uint32_t program = rd32(id), attr_count = arg(ctx, 3), stream_count = arg(ctx, 5);
    thread_local std::string key;
    key.assign(reinterpret_cast<const char *>(&program), 4);
    if (arg(ctx, 2)) key.append(ptr<char>(arg(ctx, 2)), 8 * attr_count);
    key.push_back('|');
    if (arg(ctx, 4)) key.append(ptr<char>(arg(ctx, 4)), 4 * stream_count);
    const std::lock_guard<std::mutex> lock(g_gxm_mutex);
    uint32_t &h = g_vprog_cache[key];
    if (!h) {
        auto vp = std::make_shared<VertexProgram>();
        vp->program = program;
        vp->attr_count = attr_count;
        vp->stream_count = stream_count;
        if (arg(ctx, 2)) vp->attributes.assign(ptr<uint8_t>(arg(ctx, 2)), ptr<uint8_t>(arg(ctx, 2)) + 8 * attr_count);
        if (arg(ctx, 4)) vp->streams.assign(ptr<uint8_t>(arg(ctx, 4)), ptr<uint8_t>(arg(ctx, 4)) + 4 * stream_count);
        h = new_object(0x20, "gxm:vertex-program");
        wr32(h, vp->program);
        g_vprogs[h] = vp;
    }
    wr32(out, h);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmShaderPatcherCreateFragmentProgram) {
    // (patcher, programId, outputFormat, multisampleMode, blendInfo, vertexProgram, SceGxmFragmentProgram **out)
    const uint32_t id = arg(ctx, 1), out = arg(ctx, 6);
    if (!id || !out) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    const uint32_t f[4] = {rd32(id), arg(ctx, 2), arg(ctx, 3), arg(ctx, 5) ? rd32(arg(ctx, 5)) : 0};
    thread_local std::string key;
    key.assign(reinterpret_cast<const char *>(f), sizeof f);
    if (arg(ctx, 4)) key.append(ptr<char>(arg(ctx, 4)), 4); // SceGxmBlendInfo: 4 bytes
    const std::lock_guard<std::mutex> lock(g_gxm_mutex);
    uint32_t &h = g_fprog_cache[key];
    if (!h) {
        auto fp = std::make_shared<FragmentProgram>();
        fp->program = f[0];
        fp->output_format = f[1];
        fp->msaa = f[2];
        if (arg(ctx, 4)) fp->blend.assign(ptr<uint8_t>(arg(ctx, 4)), ptr<uint8_t>(arg(ctx, 4)) + 4);
        fp->vertex_program = f[3];
        h = new_object(0x20, "gxm:fragment-program");
        wr32(h, fp->program);
        g_fprogs[h] = fp;
    }
    wr32(out, h);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmShaderPatcherReleaseVertexProgram) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmShaderPatcherReleaseFragmentProgram) { ret(ctx, SCE_OK); }

// ============================================== consultas ao binário GXP
// Cabeçalho: +0x24 parameter_count, +0x28 parameters_offset (relativo ao próprio campo),
// +0x64 default_uniform_buffer_count (em palavras de 4 bytes). Parâmetro (16 bytes): +0 name_offset
// (relativo ao parâmetro), +4 categoria:4 tipo:4 componentes:4 contêiner:4, +6 semântica,
// +7 índice de semântica, +8 tamanho do array, +12 índice de recurso.
static uint32_t gxp_param(uint32_t prog, uint32_t i) { return prog + 0x28 + rd32(prog + 0x28) + 16 * i; }

VT_HLE(sceGxmProgramGetParameterCount) { ret(ctx, arg(ctx, 0) ? rd32(arg(ctx, 0) + 0x24) : 0); }
VT_HLE(sceGxmProgramGetParameter) {
    const uint32_t prog = arg(ctx, 0), i = arg(ctx, 1);
    ret(ctx, (prog && i < rd32(prog + 0x24)) ? gxp_param(prog, i) : 0);
}
VT_HLE(sceGxmProgramFindParameterByName) {
    const uint32_t prog = arg(ctx, 0);
    const char *name = gstr(arg(ctx, 1));
    if (!prog) return ret(ctx, 0);
    const uint32_t n = rd32(prog + 0x24);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t p = gxp_param(prog, i);
        if (std::strcmp(gstr(p + rd32(p)), name) == 0)
            return ret(ctx, p);
    }
    ret(ctx, 0);
}
VT_HLE(sceGxmProgramParameterGetName) { ret(ctx, arg(ctx, 0) ? arg(ctx, 0) + rd32(arg(ctx, 0)) : 0); }
VT_HLE(sceGxmProgramParameterGetCategory) { ret(ctx, ptr<uint8_t>(arg(ctx, 0))[4] & 0xF); }
VT_HLE(sceGxmProgramParameterGetType) { ret(ctx, ptr<uint8_t>(arg(ctx, 0))[4] >> 4); }
VT_HLE(sceGxmProgramParameterGetComponentCount) { ret(ctx, ptr<uint8_t>(arg(ctx, 0))[5] & 0xF); }
VT_HLE(sceGxmProgramParameterGetContainerIndex) { ret(ctx, ptr<uint8_t>(arg(ctx, 0))[5] >> 4); }
VT_HLE(sceGxmProgramParameterGetSemantic) { ret(ctx, ptr<uint8_t>(arg(ctx, 0))[6]); }
VT_HLE(sceGxmProgramParameterGetSemanticIndex) { ret(ctx, ptr<uint8_t>(arg(ctx, 0))[7] & 0xF); }
VT_HLE(sceGxmProgramParameterGetArraySize) { ret(ctx, rd32(arg(ctx, 0) + 8)); }
VT_HLE(sceGxmProgramParameterGetResourceIndex) { ret(ctx, rd32(arg(ctx, 0) + 12)); }

// ================================================================= texturas
// Bitfields de SceGxmTexture (vita-headers/psp2/gxm.h), palavra a palavra.
namespace tex {
inline uint32_t &w(uint32_t t, int k) { return *ptr<uint32_t>(t + 4 * k); }
inline uint32_t get(uint32_t v, int lo, int n) { return (v >> lo) & ((1u << n) - 1); }
inline void set(uint32_t &v, int lo, int n, uint32_t x) { const uint32_t m = ((1u << n) - 1) << lo; v = (v & ~m) | ((x << lo) & m); }
inline uint32_t type(uint32_t t) { return get(w(t, 1), 29, 3) << 29; }
inline bool pot_dims(uint32_t ty) { return ty == 0x00000000u || ty == 0x40000000u; } // SWIZZLED, CUBE
inline int bit_width(uint32_t x) { int n = 0; while (x) { n++; x >>= 1; } return n; }
} // namespace tex

static uint32_t texture_init(arc_ctx *ctx, uint32_t ty) {
    // (texture, data, texFormat, width, height, mipCount)
    using namespace tex;
    const uint32_t t = arg(ctx, 0), data = arg(ctx, 1), fmt = arg(ctx, 2), wd = arg(ctx, 3), ht = arg(ctx, 4), mips = arg(ctx, 5);
    if (!t) return GXM_ERROR_INVALID_POINTER;
    if (wd == 0 || ht == 0 || wd > 4096 || ht > 4096 || mips > 13) return GXM_ERROR_INVALID_VALUE;
    std::memset(ptr<uint8_t>(t), 0, 16);
    uint32_t &w0 = w(t, 0), &w1 = w(t, 1), &w2 = w(t, 2), &w3 = w(t, 3);
    set(w0, 17, 4, std::min<uint32_t>(15, mips ? mips - 1 : 0)); // mip_count
    set(w0, 21, 6, 31);                                          // lod_bias neutro
    set(w0, 31, 1, fmt >> 31);                                   // format0
    set(w0, 3, 3, 1);                                            // v: CLAMP
    set(w0, 6, 3, 1);                                            // u: CLAMP
    if (pot_dims(ty)) {
        set(w1, 0, 4, bit_width(ht) - 1);
        set(w1, 16, 4, bit_width(wd) - 1);
    } else {
        set(w1, 0, 12, ht - 1);
        set(w1, 12, 12, wd - 1);
    }
    set(w1, 24, 5, (fmt >> 24) & 0x1F);
    set(w1, 29, 3, ty >> 29);
    w2 = data & ~3u;
    set(w3, 28, 3, (fmt >> 12) & 7);
    set(w3, 31, 1, 1); // normalize
    return SCE_OK;
}
VT_HLE(sceGxmTextureInitSwizzled) { ret(ctx, texture_init(ctx, 0x00000000u)); }
VT_HLE(sceGxmTextureInitSwizzledArbitrary) { ret(ctx, texture_init(ctx, 0xA0000000u)); }
VT_HLE(sceGxmTextureInitLinear) { ret(ctx, texture_init(ctx, 0x60000000u)); }
VT_HLE(sceGxmTextureInitTiled) { ret(ctx, texture_init(ctx, 0x80000000u)); }
VT_HLE(sceGxmTextureInitCube) { ret(ctx, texture_init(ctx, 0x40000000u)); }
VT_HLE(sceGxmTextureInitCubeArbitrary) { ret(ctx, texture_init(ctx, 0xE0000000u)); }
VT_HLE(sceGxmTextureInitLinearStrided) {
    // (texture, data, texFormat, width, height, byteStride): o stride ocupa os campos de mip/filtro.
    using namespace tex;
    const uint32_t t = arg(ctx, 0), data = arg(ctx, 1), fmt = arg(ctx, 2), wd = arg(ctx, 3), ht = arg(ctx, 4), stride = arg(ctx, 5);
    if (!t) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    if (wd == 0 || ht == 0 || wd > 4096 || ht > 4096 || (stride & 3) || stride < 4 || stride > 131072)
        return ret(ctx, GXM_ERROR_INVALID_VALUE);
    std::memset(ptr<uint8_t>(t), 0, 16);
    uint32_t &w0 = w(t, 0), &w1 = w(t, 1), &w2 = w(t, 2), &w3 = w(t, 3);
    const uint32_t sc = (stride >> 2) - 1;
    set(w0, 9, 1, sc & 1);
    set(w0, 10, 2, (sc >> 1) & 3);
    set(w0, 17, 4, (sc >> 3) & 0xF);
    set(w0, 21, 6, (sc >> 7) & 0x3F);
    set(w0, 31, 1, fmt >> 31);
    set(w0, 3, 3, 1);
    set(w0, 6, 3, 1);
    set(w1, 0, 12, ht - 1);
    set(w1, 12, 12, wd - 1);
    set(w1, 24, 5, (fmt >> 24) & 0x1F);
    set(w1, 29, 3, 0xC0000000u >> 29);
    w2 = data & ~3u;
    set(w3, 28, 3, (fmt >> 12) & 7);
    set(w3, 31, 1, 1);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureGetFormat) {
    using namespace tex;
    const uint32_t t = arg(ctx, 0);
    ret(ctx, (get(w(t, 0), 31, 1) << 31) | (get(w(t, 1), 24, 5) << 24) | (get(w(t, 3), 28, 3) << 12));
}
VT_HLE(sceGxmTextureGetType) { ret(ctx, tex::type(arg(ctx, 0))); }
VT_HLE(sceGxmTextureGetWidth) {
    using namespace tex;
    const uint32_t t = arg(ctx, 0);
    ret(ctx, pot_dims(type(t)) ? 1u << get(w(t, 1), 16, 4) : get(w(t, 1), 12, 12) + 1);
}
VT_HLE(sceGxmTextureGetHeight) {
    using namespace tex;
    const uint32_t t = arg(ctx, 0);
    ret(ctx, pot_dims(type(t)) ? 1u << get(w(t, 1), 0, 4) : get(w(t, 1), 0, 12) + 1);
}
VT_HLE(sceGxmTextureGetStride) {
    using namespace tex;
    const uint32_t t = arg(ctx, 0);
    if (type(t) != 0xC0000000u) return ret(ctx, 0);
    const uint32_t w0 = w(t, 0);
    const uint32_t sc = get(w0, 9, 1) | (get(w0, 10, 2) << 1) | (get(w0, 17, 4) << 3) | (get(w0, 21, 6) << 7);
    ret(ctx, (sc + 1) << 2);
}
VT_HLE(sceGxmTextureGetMipmapCount) {
    using namespace tex;
    const uint32_t t = arg(ctx, 0);
    ret(ctx, type(t) == 0xC0000000u ? 0 : get(w(t, 0), 17, 4) + 1);
}
VT_HLE(sceGxmTextureGetPalette) { ret(ctx, tex::get(tex::w(arg(ctx, 0), 3), 0, 26) << 6); }
VT_HLE(sceGxmTextureSetPalette) {
    tex::set(tex::w(arg(ctx, 0), 3), 0, 26, arg(ctx, 1) >> 6);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetMinFilter) {
    if (tex::type(arg(ctx, 0)) != 0xC0000000u) tex::set(tex::w(arg(ctx, 0), 0), 10, 2, arg(ctx, 1));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetMagFilter) {
    tex::set(tex::w(arg(ctx, 0), 0), 12, 2, arg(ctx, 1));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetUAddrMode) {
    tex::set(tex::w(arg(ctx, 0), 0), 6, 3, arg(ctx, 1));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetVAddrMode) {
    tex::set(tex::w(arg(ctx, 0), 0), 3, 3, arg(ctx, 1));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetMipFilter) {
    if (tex::type(arg(ctx, 0)) != 0xC0000000u) tex::set(tex::w(arg(ctx, 0), 0), 9, 1, arg(ctx, 1) ? 1 : 0);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetMipmapCount) {
    // mip_count guarda níveis - 1 (até 13 níveis).
    const uint32_t n = arg(ctx, 1);
    if (n > 13) return ret(ctx, GXM_ERROR_INVALID_VALUE);
    if (tex::type(arg(ctx, 0)) != 0xC0000000u) tex::set(tex::w(arg(ctx, 0), 0), 17, 4, n ? n - 1 : 0);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetLodMin) {
    // lod_min: 2 bits baixos na palavra 2 (bits 0..1), 2 altos na palavra 3 (bits 26..27).
    const uint32_t v = arg(ctx, 1);
    if (tex::type(arg(ctx, 0)) != 0xC0000000u) {
        tex::set(tex::w(arg(ctx, 0), 2), 0, 2, v & 3);
        tex::set(tex::w(arg(ctx, 0), 3), 26, 2, v >> 2);
    }
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmTextureSetLodBias) {
    if (tex::type(arg(ctx, 0)) != 0xC0000000u) tex::set(tex::w(arg(ctx, 0), 0), 21, 6, arg(ctx, 1));
    ret(ctx, SCE_OK);
}

// ============================================================= cenas e desenho
VT_HLE(sceGxmBeginScene) {
    // (context, flags, renderTarget, validRegion, vertexSyncObject, fragmentSyncObject, colorSurface, depthStencil)
    auto c = context_of(arg(ctx, 0));
    if (!c) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    c->in_scene = true;
    c->scene = Scene{ arg(ctx, 2), arg(ctx, 6), arg(ctx, 7), {} };
    if (vk_on() && arg(ctx, 6)) {
        bool load;
        {
            const std::lock_guard<std::mutex> lock(g_gxm_mutex);
            load = g_force_load.count(arg(ctx, 7)) != 0;
        }
        if (!load) gvk::begin_scene(rd32(arg(ctx, 6) + 20));
    }
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmEndScene) {
    // (context, const SceGxmNotification *vertexNotification, const SceGxmNotification *fragmentNotification)
    auto c = context_of(arg(ctx, 0));
    if (!c) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    c->in_scene = false;
    g_scenes++;
    // Sem GPU ainda: a cena "termina" já; as notificações liberam o jogo para reusar os buffers.
    for (int k = 1; k <= 2; k++)
        if (const uint32_t n = arg(ctx, k))
            if (const uint32_t addr = rd32(n))
                __atomic_store_n(ptr<uint32_t>(addr), rd32(n + 4), __ATOMIC_RELEASE);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDisplayQueueAddEntry) {
    // (oldBuffer, newBuffer, const void *callbackData)
    if (dumping()) dump_write(arg(ctx, 1));
    g_submitted++;
    // F9: captura o próximo quadro em capturas/quadro_N (desenhos, texturas, memória e os alvos que o renderizador
    // conhece), para achar defeito de imagem fora do jogo
    if (gvk::win::take_capture() && !dumping()) {
        g_dump_frame = g_submitted.load() + 1;
        g_dump_dir = "capturas/quadro_" + std::to_string(g_dump_frame);
        g_dump_textures.clear();
        std::filesystem::create_directories(g_dump_dir);
        if (FILE *f = fopen((g_dump_dir + "/alvos.txt").c_str(), "w")) {
            for (uint32_t t : gvk::targets()) fprintf(f, "%08x\n", t);
            fclose(f);
        }
        logf("vitart: F9: capturando o quadro %u em %s", g_dump_frame, g_dump_dir.c_str());
    }
    DisplayEntry e;
    if (arg(ctx, 2) && g_display_data_size)
        e.data.assign(ptr<uint8_t>(arg(ctx, 2)), ptr<uint8_t>(arg(ctx, 2)) + g_display_data_size);
    std::unique_lock<std::mutex> lock(g_dq_mutex);
    g_dq_cv.wait(lock, [] { return g_dq.size() < g_display_max_pending; });
    g_dq.push_back(std::move(e));
    lock.unlock();
    g_dq_cv.notify_all();
    ret(ctx, SCE_OK);
}

VT_HLE(sceGxmSetVertexProgram) { if (auto c = context_of(arg(ctx, 0))) c->vprog = arg(ctx, 1); }
VT_HLE(sceGxmSetFragmentProgram) { if (auto c = context_of(arg(ctx, 0))) c->fprog = arg(ctx, 1); }
VT_HLE(sceGxmSetVertexStream) {
    auto c = context_of(arg(ctx, 0));
    if (c && arg(ctx, 1) < 16) c->streams[arg(ctx, 1)] = arg(ctx, 2);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmSetFragmentTexture) {
    auto c = context_of(arg(ctx, 0));
    if (c && arg(ctx, 1) < 16) c->textures[arg(ctx, 1)] = arg(ctx, 2);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDraw) {
    // (context, primType, indexType, indexData, indexCount)
    auto c = context_of(arg(ctx, 0));
    if (!c) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    g_draws++;
    if (dumping()) {
        for (uint32_t t : c->textures) dump_texture(t);
        dump_draw(*c, arg(ctx, 1), arg(ctx, 2), arg(ctx, 3), arg(ctx, 4));
    }
    if (vk_on()) vk_draw(*c, arg(ctx, 1), arg(ctx, 2), arg(ctx, 3), arg(ctx, 4));
    if (c->in_scene && c->scene.draws.size() < 100000)
        c->scene.draws.push_back(DrawCall{ arg(ctx, 1), arg(ctx, 2), arg(ctx, 3), arg(ctx, 4), c->vprog, c->fprog });
    ret(ctx, SCE_OK);
}

// Reserva no anel do contexto o default uniform buffer do programa ativo.
static uint32_t reserve_uniforms(uint32_t &ring, uint32_t &size, uint32_t &pos, uint32_t prog_handle) {
    const uint32_t prog = prog_handle ? rd32(prog_handle) : 0;
    const uint32_t bytes = prog ? rd32(prog + 0x64) * 4 : 0;
    const uint32_t need = (bytes + 15) & ~15u;
    if (!ring || !size) return 0;
    if (pos + need > size) pos = 0;
    const uint32_t a = ring + pos;
    pos += need ? need : 16;
    return a;
}
VT_HLE(sceGxmReserveVertexDefaultUniformBuffer) {
    auto c = context_of(arg(ctx, 0));
    if (!c || !arg(ctx, 1)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    c->vuniform = reserve_uniforms(c->vertex_ring, c->vertex_ring_size, c->vertex_ring_pos, c->vprog);
    wr32(arg(ctx, 1), c->vuniform);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmReserveFragmentDefaultUniformBuffer) {
    auto c = context_of(arg(ctx, 0));
    if (!c || !arg(ctx, 1)) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    c->funiform = reserve_uniforms(c->fragment_ring, c->fragment_ring_size, c->fragment_ring_pos, c->fprog);
    wr32(arg(ctx, 1), c->funiform);
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmSetUniformDataF) {
    // (uniformBuffer, parameter, componentOffset, componentCount, const float *sourceData)
    const uint32_t buf = arg(ctx, 0), param = arg(ctx, 1), off = arg(ctx, 2), n = arg(ctx, 3), src = arg(ctx, 4);
    if (!buf || !param || !src) return ret(ctx, GXM_ERROR_INVALID_POINTER);
    const uint32_t comps = *ptr<uint8_t>(param + 5) & 15, type = *ptr<uint8_t>(param + 4) >> 4, array = rd32(param + 8);
    if (type == 0 && array > 1 && comps > 1) {
        // Array de vetores float: cada elemento ocupa comps*4 bytes alinhados a 8 (float3 -> 16), e o
        // deslocamento conta componentes dentro desses elementos. Copiar contíguo punha o 2º vec3 de
        // g_LightDir uma palavra antes e o shader lia sobra do anel (manchas no rosto do Kratos).
        const uint32_t stride = (comps * 4 + 7) & ~7u;
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t c = off + k;
            wr32(buf + 4 * rd32(param + 12) + (c / comps) * stride + (c % comps) * 4, rd32(src + 4 * k));
        }
    } else {
        const uint32_t base = buf + 4 * (rd32(param + 12) + off);
        std::memcpy(ptr<uint8_t>(base), ptr<uint8_t>(src), 4 * n);
    }
    static const bool trace_uniforms = std::getenv("VITART_TRACE_UNIFORMS") != nullptr; // getenv é caro: 1x
    if (trace_uniforms) {
        // Diagnóstico: quem envia cada uniform (uma linha por par chamador/nome).
        static std::mutex mu;
        static std::set<std::pair<uint32_t, std::string>> seen;
        const std::string name = gstr(param + rd32(param));
        const std::lock_guard<std::mutex> lock(mu);
        if (seen.insert({ ctx->r[14], name }).second) {
            const float *f = ptr<float>(src);
            logf("vitart: uniform %s n=%u off=%u src=0x%08x lr=0x%08x primeiros: %g %g %g %g | %g %g %g %g", name.c_str(), n, off,
                src, ctx->r[14], f[0], f[1], f[2], f[3], n > 15 ? f[12] : 0, n > 15 ? f[13] : 0, n > 15 ? f[14] : 0, n > 15 ? f[15] : 0);
        }
    }
    ret(ctx, SCE_OK);
}

// Desenho pré-computado: o estado vive na memória que o jogo fornece.
VT_HLE(sceGxmGetPrecomputedDrawSize) { ret(ctx, 0x40); }
VT_HLE(sceGxmPrecomputedDrawInit) {
    // (state, vertexProgram, memory)
    std::memset(ptr<uint8_t>(arg(ctx, 0)), 0, 0x14);
    wr32(arg(ctx, 0) + 0, arg(ctx, 1));
    wr32(arg(ctx, 0) + 4, arg(ctx, 2));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmPrecomputedDrawSetParams) {
    // (state, primType, indexType, indexData, indexCount): guardado na memória do estado
    const uint32_t mem = rd32(arg(ctx, 0) + 4);
    if (mem) {
        wr32(mem + 0, arg(ctx, 1));
        wr32(mem + 4, arg(ctx, 2));
        wr32(mem + 8, arg(ctx, 3));
        wr32(mem + 12, arg(ctx, 4));
    }
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmPrecomputedDrawSetVertexStream) {
    const uint32_t mem = rd32(arg(ctx, 0) + 4);
    if (mem && arg(ctx, 1) < 8) wr32(mem + 16 + 4 * arg(ctx, 1), arg(ctx, 2));
    ret(ctx, SCE_OK);
}
VT_HLE(sceGxmDrawPrecomputed) {
    // (context, const SceGxmPrecomputedDraw *state): programa de vértice e streams vêm do estado.
    g_draws++;
    const uint32_t st = arg(ctx, 1);
    if (st && vk_on())
        if (auto c = context_of(arg(ctx, 0))) {
            Context tmp = *c;
            tmp.vprog = rd32(st);
            const uint32_t mem = rd32(st + 4);
            for (int i = 0; i < 8; i++) tmp.streams[i] = rd32(mem + 16 + 4 * i);
            vk_draw(tmp, rd32(mem), rd32(mem + 4), rd32(mem + 8), rd32(mem + 12));
        }
    if (st && dumping())
        if (auto c = context_of(arg(ctx, 0))) {
            Context tmp = *c;
            tmp.vprog = rd32(st);
            const uint32_t mem = rd32(st + 4);
            for (int i = 0; i < 8; i++) tmp.streams[i] = rd32(mem + 16 + 4 * i);
            for (uint32_t t : tmp.textures) dump_texture(t);
            dump_draw(tmp, rd32(mem), rd32(mem + 4), rd32(mem + 8), rd32(mem + 12));
        }
    ret(ctx, SCE_OK);
}

// Estado fixo: só registrado quando o renderizador existir; por ora aceito.
VT_HLE(sceGxmSetViewport) {
    // (context, xOffset, xScale, yOffset, yScale, zOffset, zScale): guarda r1..r3+pilha e s0..s5
    if (auto c = context_of(arg(ctx, 0)))
        for (int i = 0; i < 6; i++) {
            c->viewport_r[i] = arg(ctx, 1 + i);
            c->viewport_s[i] = (uint32_t)(ctx->d[i / 2] >> (32 * (i & 1)));
        }
}
VT_HLE(sceGxmSetCullMode) { if (auto c = context_of(arg(ctx, 0))) c->cull = arg(ctx, 1); }
VT_HLE(sceGxmSetTwoSidedEnable) { if (auto c = context_of(arg(ctx, 0))) c->two_sided = arg(ctx, 1); }
VT_HLE(sceGxmSetFrontDepthFunc) { if (auto c = context_of(arg(ctx, 0))) c->depth_func = arg(ctx, 1); }
VT_HLE(sceGxmSetBackDepthFunc) {}
VT_HLE(sceGxmSetFrontDepthWriteEnable) { if (auto c = context_of(arg(ctx, 0))) c->depth_write = arg(ctx, 1); }
VT_HLE(sceGxmSetBackDepthWriteEnable) {}
// (context, func, stencilFail, depthFail, depthPass, compareMask, writeMask): func em bits 25..27, as
// operações e as funções na mesma ordem do Vulkan.
static void set_stencil(arc_ctx *ctx, bool front) {
    auto c = context_of(arg(ctx, 0));
    if (!c) return;
    gvk::Stencil &st = front ? c->stencil_front : c->stencil_back;
    st.func = (uint8_t)((arg(ctx, 1) >> 25) & 7);
    st.fail = (uint8_t)(arg(ctx, 2) & 7);
    st.zfail = (uint8_t)(arg(ctx, 3) & 7);
    st.zpass = (uint8_t)(arg(ctx, 4) & 7);
    st.cmask = (uint8_t)arg(ctx, 5);
    st.wmask = (uint8_t)arg(ctx, 6);
}
VT_HLE(sceGxmSetFrontStencilFunc) { set_stencil(ctx, true); }
VT_HLE(sceGxmSetBackStencilFunc) { set_stencil(ctx, false); }
VT_HLE(sceGxmSetFrontStencilRef) { if (auto c = context_of(arg(ctx, 0))) c->stencil_front.ref = (uint8_t)arg(ctx, 1); }
VT_HLE(sceGxmSetBackStencilRef) { if (auto c = context_of(arg(ctx, 0))) c->stencil_back.ref = (uint8_t)arg(ctx, 1); }
VT_HLE(sceGxmSetFrontPolygonMode) {}
VT_HLE(sceGxmSetUserMarker) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmPushUserMarker) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmPopUserMarker) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmPadHeartbeat) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmSetRegionClip) {}
VT_HLE(sceGxmSetFrontPointLineWidth) {}
VT_HLE(sceGxmFinish) { ret(ctx, SCE_OK); }
VT_HLE(sceGxmGetNotificationRegion) {
    // Região de notificações (palavras que a GPU escreve ao terminar): memória do guest zerada.
    static const uint32_t region = new_object(0x1000, "gxm:notification-region");
    ret(ctx, region);
}
VT_HLE(sceGxmProgramParameterGetIndex) {
    const uint32_t prog = arg(ctx, 0), param = arg(ctx, 1);
    ret(ctx, prog && param ? (param - gxp_param(prog, 0)) / 16 : 0);
}
// Transferências 2D: o resultado não é desenhado (os alvos vivem na GPU); a notificação é escrita para
// o jogo não esperar para sempre. Registro do uso para saber se fazem falta.
static void transfer_notify(uint32_t note, const char *what) {
    static std::atomic<int> n{0};
    if (n++ < 4) logf("vitart: %s (sem efeito; notificação 0x%08x)", what, note);
    if (note && rd32(note)) wr32(rd32(note), rd32(note + 4)); // SceGxmNotification {address, value}
}
VT_HLE(sceGxmTransferCopy) { transfer_notify(arg(ctx, 19), "sceGxmTransferCopy"); ret(ctx, SCE_OK); }
VT_HLE(sceGxmTransferDownscale) { transfer_notify(arg(ctx, 14), "sceGxmTransferDownscale"); ret(ctx, SCE_OK); }

} // namespace vt
