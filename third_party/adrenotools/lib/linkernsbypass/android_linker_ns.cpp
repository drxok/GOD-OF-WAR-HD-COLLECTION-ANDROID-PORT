// SPDX-License-Identifier: BSD-2-Clause
// Copyright © 2021 Billy Laws


#include <array>
#include <cstdio>
#include <cstdlib>
#include <errno.h>
#include <dlfcn.h>
#include <unistd.h>
#include <fcntl.h>
#include <android/dlext.h>
#include <android/log.h>
#include <android/api-level.h>
#include <sys/mman.h>
#include "elf_soname_patcher.h"
#include "android_linker_ns.h"

using loader_android_create_namespace_t = android_namespace_t *(*)(const char *, const char *, const char *, uint64_t, const char *, android_namespace_t *, const void *);
static loader_android_create_namespace_t loader_android_create_namespace;

static bool lib_loaded;
static bool lib_tried; // fork drxok: resolve_linker_symbols já rodou

static void resolve_linker_symbols();

// Fork drxok: resolve na hora se o construtor ainda não rodou. O vkshim abre o driver no construtor dele, na mesma
// .so; a ordem dos construtores de arquivos diferentes não é garantida e a libadrenotools podia perguntar antes.
bool linkernsbypass_load_status() {
    if (!lib_tried) resolve_linker_symbols();
    return lib_loaded;
}

struct android_namespace_t *android_create_namespace(const char *name,
                                                     const char *ld_library_path,
                                                     const char *default_library_path,
                                                     uint64_t type,
                                                     const char *permitted_when_isolated_path,
                                                     android_namespace_t *parent_namespace) {
    auto caller{__builtin_return_address(0)};
    return loader_android_create_namespace(name, ld_library_path, default_library_path, type,
                                           permitted_when_isolated_path, parent_namespace, caller);
}

struct android_namespace_t *android_create_namespace_escape(const char *name,
                                                            const char *ld_library_path,
                                                            const char *default_library_path,
                                                            uint64_t type,
                                                            const char *permitted_when_isolated_path,
                                                            android_namespace_t *parent_namespace) {
    auto caller{reinterpret_cast<void *>(&dlopen)};
    return loader_android_create_namespace(name, ld_library_path, default_library_path, type,
                                           permitted_when_isolated_path, parent_namespace, caller);
}

android_get_exported_namespace_t android_get_exported_namespace;

android_link_namespaces_all_libs_t android_link_namespaces_all_libs;

android_link_namespaces_t android_link_namespaces;

bool linkernsbypass_link_namespace_to_default_all_libs(android_namespace_t *to) {
    static auto defaultNs{android_create_namespace_escape("default_copy", nullptr, nullptr, ANDROID_NAMESPACE_TYPE_SHARED, nullptr, nullptr)};
    return android_link_namespaces_all_libs(to, defaultNs);
}

void *linkernsbypass_namespace_dlopen(const char *filename, int flags, android_namespace_t *ns) {
    android_dlextinfo extInfo{
        .flags = ANDROID_DLEXT_USE_NAMESPACE,
        .library_namespace = ns
    };

    return android_dlopen_ext(filename, flags, &extInfo);
}

#ifndef __NR_memfd_create
    #if defined(__aarch64__)
        #define __NR_memfd_create 279
    #else
        #error Unsupported target architecture!
    #endif
#endif

void *linkernsbypass_namespace_dlopen_unique(const char *libPath, const char *libTargetDir, int flags, android_namespace_t *ns) {
    static std::array<char, PATH_MAX> PathBuf{};

    static uint16_t TargetId{};

    int libTargetFd{[&] () {
        if (libTargetDir) {
            snprintf(PathBuf.data(), PathBuf.size(), "%s/%d_patched.so", libTargetDir, TargetId);
            return open(PathBuf.data(), O_CREAT | O_RDWR, S_IRUSR | S_IWUSR);
        } else {
            errno = 0;
            int fd{static_cast<int>(syscall(__NR_memfd_create, libPath, 0))};
            if (errno == ENOSYS || fd < 0)
                return -1;
            else
                return fd;
        }
    }()};
    if (libTargetFd == -1)
        return nullptr;

    std::array<char, 3> sonameOverwrite{};
    snprintf(sonameOverwrite.data(), sonameOverwrite.size(), "%03u", TargetId++);

    if (!elf_soname_patch(libPath, libTargetFd, sonameOverwrite.data()))
        return nullptr;

    android_dlextinfo hookExtInfo{
        .flags = ANDROID_DLEXT_USE_NAMESPACE | ANDROID_DLEXT_USE_LIBRARY_FD,
        .library_fd = libTargetFd,
        .library_namespace = ns
    };

    snprintf(PathBuf.data(), PathBuf.size(), "/proc/self/fd/%d", libTargetFd);

    return android_dlopen_ext(PathBuf.data(), flags, &hookExtInfo);
}

static void *align_ptr(void *ptr) {
    return reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(ptr) & ~(getpagesize() - 1));
}

// Fork drxok: caminho alternativo. No Android 11 de alguns aparelhos (Moto Edge 2020) a procura do primeiro BL dentro
// do dlopen não chega ao __loader_dlopen e a libadrenotools falhava com "Could not load linkernsbypass" (o Turnip
// não abria). As funções __loader_* que faltam estão na tabela de símbolos dinâmicos do próprio linker64: lê o ELF do
// arquivo e soma o endereço onde ele está carregado (/proc/self/maps).
#include <elf.h>
#include <cstring>
#include <string>
#include <vector>

#define NSB_LOG(...) __android_log_print(ANDROID_LOG_INFO, "nsbypass", __VA_ARGS__)

static bool resolve_from_linker_elf() {
    std::string path;
    uintptr_t base{};
    if (FILE *maps{fopen("/proc/self/maps", "r")}) {
        char line[1024];
        while (fgets(line, sizeof line, maps)) {
            unsigned long start, offset;
            char perms[8], file[768] = "";
            if (sscanf(line, "%lx-%*lx %7s %lx %*s %*s %767s", &start, perms, &offset, file) < 3) continue;
            const char *slash{strrchr(file, '/')};
            if (!slash || strcmp(slash + 1, "linker64") != 0 || offset != 0) continue;
            path = file, base = start;
            break;
        }
        fclose(maps);
    }
    if (path.empty()) { NSB_LOG("linker64 não achado em /proc/self/maps"); return false; }
    FILE *f{fopen(path.c_str(), "rb")};
    if (!f) { NSB_LOG("não abriu %s", path.c_str()); return false; }
    fseek(f, 0, SEEK_END);
    std::vector<uint8_t> elf(static_cast<size_t>(ftell(f)));
    fseek(f, 0, SEEK_SET);
    const bool ok{fread(elf.data(), 1, elf.size(), f) == elf.size()};
    fclose(f);
    if (!ok || elf.size() < sizeof(Elf64_Ehdr) || memcmp(elf.data(), ELFMAG, SELFMAG) != 0) return false;
    auto eh{reinterpret_cast<const Elf64_Ehdr *>(elf.data())};
    if (eh->e_shoff + static_cast<size_t>(eh->e_shnum) * sizeof(Elf64_Shdr) > elf.size()) return false;
    auto sh{reinterpret_cast<const Elf64_Shdr *>(elf.data() + eh->e_shoff)};
    // endereço virtual do primeiro PT_LOAD (normalmente 0) para converter st_value em endereço real
    uintptr_t vaddr0{};
    auto ph{reinterpret_cast<const Elf64_Phdr *>(elf.data() + eh->e_phoff)};
    for (int i = 0; i < eh->e_phnum; i++)
        if (ph[i].p_type == PT_LOAD) { vaddr0 = ph[i].p_vaddr & ~static_cast<uintptr_t>(getpagesize() - 1); break; }
    auto find{[&](const char *want) -> void * {
        for (int pass = 0; pass < 2; pass++) // .dynsym, depois .symtab
            for (int i = 0; i < eh->e_shnum; i++) {
                if (sh[i].sh_type != (pass ? SHT_SYMTAB : SHT_DYNSYM) || sh[i].sh_link >= eh->e_shnum) continue;
                const Elf64_Shdr &strs{sh[sh[i].sh_link]};
                if (sh[i].sh_offset + sh[i].sh_size > elf.size() || strs.sh_offset + strs.sh_size > elf.size()) continue;
                auto syms{reinterpret_cast<const Elf64_Sym *>(elf.data() + sh[i].sh_offset)};
                const size_t n{sh[i].sh_size / sizeof(Elf64_Sym)};
                for (size_t k = 0; k < n; k++) {
                    if (!syms[k].st_value || syms[k].st_name >= strs.sh_size) continue;
                    if (strcmp(reinterpret_cast<const char *>(elf.data() + strs.sh_offset + syms[k].st_name), want) == 0)
                        return reinterpret_cast<void *>(base + syms[k].st_value - vaddr0);
                }
            }
        return nullptr;
    }};
    auto link_all{reinterpret_cast<android_link_namespaces_all_libs_t>(find("__loader_android_link_namespaces_all_libs"))};
    auto link{reinterpret_cast<android_link_namespaces_t>(find("__loader_android_link_namespaces"))};
    auto create{reinterpret_cast<loader_android_create_namespace_t>(find("__loader_android_create_namespace"))};
    auto exported{reinterpret_cast<android_get_exported_namespace_t>(find("__loader_android_get_exported_namespace"))};
    NSB_LOG("símbolos do %s (base %lx): link_all %p link %p create %p exported %p", path.c_str(), static_cast<unsigned long>(base),
            reinterpret_cast<void *>(link_all), reinterpret_cast<void *>(link), reinterpret_cast<void *>(create),
            reinterpret_cast<void *>(exported));
    if (!link_all || !link || !create || !exported) return false;
    android_link_namespaces_all_libs = link_all, android_link_namespaces = link;
    loader_android_create_namespace = create, android_get_exported_namespace = exported;
    return true;
}

static void resolve_linker_symbols_original();

__attribute__((constructor)) static void resolve_linker_symbols() {
    if (lib_tried) return;
    lib_tried = true;
    if (android_get_device_api_level() < 28)
        return;
    resolve_linker_symbols_original();
    if (lib_loaded) return;
    NSB_LOG("caminho original falhou; tentando a tabela de símbolos do linker64");
    lib_loaded = resolve_from_linker_elf();
    NSB_LOG("linkernsbypass pelo linker64: %s", lib_loaded ? "ok" : "falhou");
}

static void resolve_linker_symbols_original() {
    using loader_dlopen_t = void *(*)(const char *, int, const void *);

    auto loader_dlopen{[]() {
        union BranchLinked {
            uint32_t raw;

            struct {
                int32_t offset : 26;
                uint8_t sig : 6;
            };

            bool Verify() {
                return sig == 0x25;
            }
        };
        static_assert(sizeof(BranchLinked) == 4, "BranchLinked is wrong size");

        mprotect(align_ptr(reinterpret_cast<void *>(&dlopen)), getpagesize(), PROT_WRITE | PROT_READ | PROT_EXEC);

        auto blInstr{reinterpret_cast<BranchLinked *>(&dlopen)};
        int limite{64}; // fork drxok: no máximo 64 instruções (antes varria sem fim)
        while (!blInstr->Verify() && --limite)
            blInstr++;
        if (!limite)
            return static_cast<loader_dlopen_t>(nullptr);

        return reinterpret_cast<loader_dlopen_t>(blInstr + blInstr->offset);
    }()};

    if (!loader_dlopen) {
        NSB_LOG("BL para o __loader_dlopen não achado no dlopen");
        return;
    }
    mprotect(align_ptr(reinterpret_cast<void *>(&loader_dlopen)), getpagesize(), PROT_WRITE | PROT_READ | PROT_EXEC);

    auto ldHandle{loader_dlopen("ld-android.so", RTLD_LAZY, reinterpret_cast<void *>(&dlopen))};
    if (!ldHandle) NSB_LOG("ld-android.so não abriu pelo __loader_dlopen");
    if (!ldHandle)
        return;

    android_link_namespaces_all_libs = reinterpret_cast<android_link_namespaces_all_libs_t>(dlsym(ldHandle, "__loader_android_link_namespaces_all_libs"));
    if (!android_link_namespaces_all_libs)
        return;

    android_link_namespaces = reinterpret_cast<android_link_namespaces_t>(dlsym(ldHandle, "__loader_android_link_namespaces"));
    if (!android_link_namespaces)
        return;

    auto libdlAndroidHandle{loader_dlopen("libdl_android.so", RTLD_LAZY, reinterpret_cast<void *>(&dlopen))};
    if (!libdlAndroidHandle)
        return;

    loader_android_create_namespace = reinterpret_cast<loader_android_create_namespace_t>(dlsym(libdlAndroidHandle, "__loader_android_create_namespace"));
    if (!loader_android_create_namespace)
        return;

    android_get_exported_namespace = reinterpret_cast<android_get_exported_namespace_t>(dlsym(libdlAndroidHandle, "__loader_android_get_exported_namespace"));
    if (!android_get_exported_namespace)
        return;

    lib_loaded = true;
}
