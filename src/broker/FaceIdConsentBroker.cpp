#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef NTDDI_VERSION
#define NTDDI_VERSION 0x0A000000
#endif
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#include <uiautomation.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <mutex>
#include <string>
#include <thread>

#ifndef EVENT_OBJECT_UNCLOAKED
#define EVENT_OBJECT_UNCLOAKED 0x8018
#endif

namespace {

constexpr wchar_t kMutexName[]       = L"Local\\FaceUnlockConsentBrokerSingleton_v1";
constexpr wchar_t kBrokerWndClass[]  = L"FaceUnlockConsentBrokerMsgWnd";
constexpr wchar_t kTargetDialogCls[] = L"Credential Dialog Xaml Host";
constexpr wchar_t kProviderDllPath[] = L"C:\\ProgramData\\FaceUnlock\\bin\\FaceCredentialProvider.dll";
constexpr wchar_t kEmbeddingsPath[]  = L"C:\\ProgramData\\FaceUnlock\\embeddings.bin";
constexpr wchar_t kPinVaultPath[]    = L"C:\\ProgramData\\FaceUnlock\\vault\\pin.dpapi";

constexpr UINT WM_APP_CONSENT_CANDIDATE = WM_APP + 0x41;

// CUIAutomation CLSID & IUIAutomation IID (avoids toolchain libuuid mismatches)
const CLSID kClsidCUIAutomation = {
    0xff48dba4, 0x60ef, 0x4201, { 0xaa, 0x87, 0x54, 0x10, 0x3e, 0xef, 0x59, 0x4e }
};
const IID kIidIUIAutomation = {
    0x30cbe57d, 0xd9d0, 0x452a, { 0xab, 0x13, 0x7a, 0xc5, 0xac, 0x48, 0x25, 0xee }
};

using FnHudStart          = void*(WINAPI*)();
using FnHudFinish         = void(WINAPI*)(void*, BOOL);
using FnHudAbort          = void(WINAPI*)(void*);
using FnVerifyFaceConsent = BOOL(WINAPI*)(HWND, DWORD, DWORD, BOOL*, float*, BOOL*, DWORD*);
using FnDecryptVaultPinW  = BOOL(WINAPI*)(LPWSTR, DWORD);

struct ProviderDllExports {
    HMODULE hDll = nullptr;
    FnHudStart hudStart = nullptr;
    FnHudFinish hudFinish = nullptr;
    FnHudAbort hudAbort = nullptr;
    FnVerifyFaceConsent verifyConsent = nullptr;
    FnDecryptVaultPinW decryptPin = nullptr;
};

std::mutex g_dllMutex;
ProviderDllExports g_provider{};

HWND g_msgHwnd = nullptr;
std::atomic<bool> g_scanActive{ false };
std::atomic<bool> g_shuttingDown{ false };
HWND g_lastFailedHwnd = nullptr;
HWND g_lastSucceededHwnd = nullptr;
ULONGLONG g_lastScanEndTick = 0;
wchar_t g_expectedBrokerPath[MAX_PATH]{};

void InitExpectedBrokerPath() noexcept {
    wchar_t sysDir[MAX_PATH]{};
    UINT sysLen = GetSystemDirectoryW(sysDir, MAX_PATH);
    if (sysLen > 0 && sysLen < MAX_PATH - 32) {
        std::swprintf(g_expectedBrokerPath, MAX_PATH, L"%ls\\CredentialUIBroker.exe", sysDir);
    }
}

void LogBroker(const char* fmt, ...) {
    const wchar_t* dir  = L"C:\\ProgramData\\FaceUnlock\\logs";
    const wchar_t* path = L"C:\\ProgramData\\FaceUnlock\\logs\\consent_broker.log";
    CreateDirectoryW(dir, nullptr);

    WIN32_FILE_ATTRIBUTE_DATA attr{};
    bool tooBig = GetFileAttributesExW(path, GetFileExInfoStandard, &attr) &&
                  (attr.nFileSizeHigh != 0 || attr.nFileSizeLow > 128u * 1024u);
    HANDLE file = CreateFileW(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                              tooBig ? CREATE_ALWAYS : OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;

    SYSTEMTIME st{};
    GetLocalTime(&st);
    char line[512]{};
    int n = std::snprintf(line, sizeof(line), "%02u:%02u:%02u.%03u ",
                          st.wHour, st.wMinute, st.wSecond, st.wMilliseconds);
    va_list args;
    va_start(args, fmt);
    int m = std::vsnprintf(line + n, sizeof(line) - n - 3, fmt, args);
    va_end(args);
    if (m > 0) {
        n += (std::min)(m, static_cast<int>(sizeof(line)) - n - 3);
    }
    line[n++] = '\r';
    line[n++] = '\n';

    DWORD written = 0;
    WriteFile(file, line, static_cast<DWORD>(n), &written, nullptr);
    CloseHandle(file);
}

void TrimProcessMemory() noexcept {
    CoFreeUnusedLibraries();
    K32EmptyWorkingSet(GetCurrentProcess());
}

bool FileExists(const wchar_t* path) noexcept {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

bool ContainsCaseInsensitive(const std::wstring& haystack, const wchar_t* needle) {
    if (!needle || !needle[0] || haystack.empty()) return false;
    std::wstring h = haystack;
    std::wstring n = needle;
    std::transform(h.begin(), h.end(), h.begin(), ::towlower);
    std::transform(n.begin(), n.end(), n.begin(), ::towlower);
    return h.find(n) != std::wstring::npos;
}

// Strictly verifies that `hwnd` is a top-level `Credential Dialog Xaml Host` owned by the
// authentic OS binary `<System32>\CredentialUIBroker.exe` (prevents window-class spoofing).
bool IsTrustedCredentialBrokerWindow(HWND hwnd) noexcept {
    if (!hwnd || !IsWindow(hwnd) || !IsWindowVisible(hwnd)) {
        return false;
    }

    wchar_t cls[64]{};
    if (GetClassNameW(hwnd, cls, 64) <= 0 || std::wcscmp(cls, kTargetDialogCls) != 0) {
        return false;
    }

    DWORD pid = 0;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == 0) return false;

    HANDLE hProc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!hProc) return false;

    wchar_t procPath[MAX_PATH]{};
    DWORD cch = MAX_PATH;
    BOOL ok = QueryFullProcessImageNameW(hProc, 0, procPath, &cch);
    CloseHandle(hProc);
    if (!ok || cch == 0 || g_expectedBrokerPath[0] == L'\0') return false;

    return _wcsicmp(procPath, g_expectedBrokerPath) == 0;
}

struct ConsentDialogProbe {
    int totalElements = 0;
    int secretEditCount = 0;
    int plainEditCount = 0;
    int uiaFocusedPid = 0;
    CONTROLTYPEID uiaFocusedType = 0;
    bool uiaFocusedIsPassword = false;
    bool hasPinMarker = false;
    bool isPinConsentDialog = false;
    bool focusedPinBox = false;
};

// Inspects the XAML UIA tree of CredentialUIBroker.exe to distinguish a local Windows Hello
// PIN / UserConsentVerifier prompt ("Making sure it's you" / "Enter your PIN") from remote
// server / SMB username+password prompts, and optionally snaps focus into the PIN box.
ConsentDialogProbe InspectCredentialDialogUia(HWND targetHwnd, bool focusPinField) noexcept {
    ConsentDialogProbe probe{};
    if (!IsTrustedCredentialBrokerWindow(targetHwnd)) {
        return probe;
    }

    HRESULT hrCom = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IUIAutomation* uia = nullptr;
    if (SUCCEEDED(CoCreateInstance(kClsidCUIAutomation, nullptr, CLSCTX_INPROC_SERVER,
                                   kIidIUIAutomation, reinterpret_cast<void**>(&uia))) && uia) {
        IUIAutomationElement* root = nullptr;
        if (SUCCEEDED(uia->ElementFromHandle(targetHwnd, &root)) && root) {
            IUIAutomationCondition* trueCond = nullptr;
            if (SUCCEEDED(uia->CreateTrueCondition(&trueCond)) && trueCond) {
                IUIAutomationElementArray* all = nullptr;
                if (SUCCEEDED(root->FindAll(TreeScope_Descendants, trueCond, &all)) && all) {
                    int count = 0;
                    all->get_Length(&count);
                    probe.totalElements = count;

                    IUIAutomationElement* pinElem = nullptr;
                    for (int i = 0; i < count; ++i) {
                        IUIAutomationElement* el = nullptr;
                        if (FAILED(all->GetElement(i, &el)) || !el) continue;

                        CONTROLTYPEID ctrlType = 0;
                        el->get_CurrentControlType(&ctrlType);

                        BSTR bName = nullptr;
                        std::wstring name;
                        if (SUCCEEDED(el->get_CurrentName(&bName)) && bName) {
                            name = bName;
                            SysFreeString(bName);
                        }

                        BSTR bAutoId = nullptr;
                        std::wstring autoId;
                        if (SUCCEEDED(el->get_CurrentAutomationId(&bAutoId)) && bAutoId) {
                            autoId = bAutoId;
                            SysFreeString(bAutoId);
                        }

                        if (!probe.hasPinMarker) {
                            if (ContainsCaseInsensitive(name, L"pin") ||
                                ContainsCaseInsensitive(name, L"making sure") ||
                                ContainsCaseInsensitive(name, L"đảm bảo") ||
                                ContainsCaseInsensitive(name, L"xác minh") ||
                                ContainsCaseInsensitive(name, L"xác nhận") ||
                                ContainsCaseInsensitive(name, L"passkey") ||
                                ContainsCaseInsensitive(name, L"windows security") ||
                                ContainsCaseInsensitive(name, L"bảo mật windows")) {
                                probe.hasPinMarker = true;
                            }
                        }

                        if (ctrlType == UIA_EditControlTypeId) {
                            BOOL offscreen = FALSE;
                            BOOL enabled = TRUE;
                            el->get_CurrentIsOffscreen(&offscreen);
                            el->get_CurrentIsEnabled(&enabled);

                            if (!offscreen && enabled) {
                                BOOL isPw = FALSE;
                                el->get_CurrentIsPassword(&isPw);
                                if (isPw || ContainsCaseInsensitive(autoId, L"PasswordField")) {
                                    probe.secretEditCount++;
                                    if (!pinElem) {
                                        pinElem = el;
                                        pinElem->AddRef();
                                    }
                                } else {
                                    probe.plainEditCount++;
                                }
                            }
                        }

                        el->Release();
                    }

                    if (probe.secretEditCount == 1 && probe.plainEditCount == 0 && probe.hasPinMarker) {
                        probe.isPinConsentDialog = true;
                        if (focusPinField && pinElem) {
                            if (SUCCEEDED(pinElem->SetFocus())) {
                                probe.focusedPinBox = true;
                            }
                        }
                    }

                    if (pinElem) {
                        pinElem->Release();
                    }
                    all->Release();
                }
                trueCond->Release();
            }
            root->Release();
        }

        if (focusPinField) {
            Sleep(25);
        }
        IUIAutomationElement* focusedEl = nullptr;
        if (SUCCEEDED(uia->GetFocusedElement(&focusedEl)) && focusedEl) {
            focusedEl->get_CurrentProcessId(&probe.uiaFocusedPid);
            focusedEl->get_CurrentControlType(&probe.uiaFocusedType);
            BOOL isPw = FALSE;
            if (SUCCEEDED(focusedEl->get_CurrentIsPassword(&isPw))) {
                probe.uiaFocusedIsPassword = (isPw != FALSE);
            }
            focusedEl->Release();
        }

        uia->Release();
    }

    if (SUCCEEDED(hrCom)) {
        CoUninitialize();
    }
    return probe;
}

void ForceActivateCredentialDialog(HWND targetHwnd) noexcept {
    HWND fg = GetForegroundWindow();
    DWORD curTid = GetCurrentThreadId();
    DWORD fgTid = fg ? GetWindowThreadProcessId(fg, nullptr) : 0;
    DWORD targetTid = GetWindowThreadProcessId(targetHwnd, nullptr);

    if (fgTid && fgTid != curTid) {
        AttachThreadInput(curTid, fgTid, TRUE);
    }
    if (targetTid && targetTid != curTid && targetTid != fgTid) {
        AttachThreadInput(curTid, targetTid, TRUE);
    }

    SetForegroundWindow(targetHwnd);
    BringWindowToTop(targetHwnd);
    SetActiveWindow(targetHwnd);

    if (targetTid && targetTid != curTid && targetTid != fgTid) {
        AttachThreadInput(curTid, targetTid, FALSE);
    }
    if (fgTid && fgTid != curTid) {
        AttachThreadInput(curTid, fgTid, FALSE);
    }
}

bool SendSingleCharInput(wchar_t ch) noexcept {
    INPUT down{};
    INPUT up{};
    if (ch >= L'0' && ch <= L'9') {
        WORD vk = static_cast<WORD>('0' + (ch - L'0'));
        WORD scan = static_cast<WORD>(MapVirtualKeyW(vk, MAPVK_VK_TO_VSC));
        down.type = INPUT_KEYBOARD;
        down.ki.wVk = vk;
        down.ki.wScan = scan;

        up.type = INPUT_KEYBOARD;
        up.ki.wVk = vk;
        up.ki.wScan = scan;
        up.ki.dwFlags = KEYEVENTF_KEYUP;
    } else {
        down.type = INPUT_KEYBOARD;
        down.ki.wScan = ch;
        down.ki.dwFlags = KEYEVENTF_UNICODE;

        up.type = INPUT_KEYBOARD;
        up.ki.wScan = ch;
        up.ki.dwFlags = KEYEVENTF_UNICODE | KEYEVENTF_KEYUP;
    }
    if (SendInput(1, &down, sizeof(INPUT)) != 1) return false;
    Sleep(6);
    return SendInput(1, &up, sizeof(INPUT)) == 1;
}

void SendEnterKey() noexcept {
    WORD scan = static_cast<WORD>(MapVirtualKeyW(VK_RETURN, MAPVK_VK_TO_VSC));
    INPUT down{};
    down.type = INPUT_KEYBOARD;
    down.ki.wVk = VK_RETURN;
    down.ki.wScan = scan;

    INPUT up = down;
    up.ki.dwFlags = KEYEVENTF_KEYUP;

    SendInput(1, &down, sizeof(INPUT));
    Sleep(10);
    SendInput(1, &up, sizeof(INPUT));
}

bool IsForegroundRelatedToBroker(HWND targetHwnd, DWORD brokerPid, HWND ownerHwnd, HWND rootOwnerHwnd) noexcept {
    HWND fg = GetForegroundWindow();
    if (!fg) return false;
    if (fg == targetHwnd || (ownerHwnd && fg == ownerHwnd) || (rootOwnerHwnd && fg == rootOwnerHwnd)) {
        return true;
    }
    DWORD fgPid = 0;
    GetWindowThreadProcessId(fg, &fgPid);
    return (fgPid != 0 && fgPid == brokerPid);
}

bool InjectPinToVerifiedBroker(HWND targetHwnd, const wchar_t* pin, size_t len) noexcept {
    if (!pin || len == 0 || !IsTrustedCredentialBrokerWindow(targetHwnd)) {
        return false;
    }

    DWORD brokerPid = 0;
    GetWindowThreadProcessId(targetHwnd, &brokerPid);
    if (brokerPid == 0) return false;

    HWND ownerHwnd = GetWindow(targetHwnd, GW_OWNER);
    HWND rootOwnerHwnd = GetAncestor(targetHwnd, GA_ROOTOWNER);

    ConsentDialogProbe probe = InspectCredentialDialogUia(targetHwnd, true);
    if (!probe.isPinConsentDialog) {
        LogBroker("Inject aborted: dialog UIA no longer matches PIN consent");
        return false;
    }

    // If keyboard focus is not yet inside CredentialUIBroker's PasswordBox, activate the dialog and re-focus.
    if (static_cast<DWORD>(probe.uiaFocusedPid) != brokerPid || !probe.uiaFocusedIsPassword) {
        ForceActivateCredentialDialog(targetHwnd);
        Sleep(35);
        probe = InspectCredentialDialogUia(targetHwnd, true);
    }

    HWND fg = GetForegroundWindow();
    DWORD fgPid = 0;
    if (fg) GetWindowThreadProcessId(fg, &fgPid);

    const bool uiaConfirmedFocus =
        (static_cast<DWORD>(probe.uiaFocusedPid) == brokerPid && probe.uiaFocusedIsPassword);
    const bool fgRelated =
        IsForegroundRelatedToBroker(targetHwnd, brokerPid, ownerHwnd, rootOwnerHwnd);

    LogBroker("Pre-inject state: brokerPid=%lu fg=%p fgPid=%lu owner=%p uiaFocusPid=%d uiaPw=%d focusedBox=%d",
              brokerPid, reinterpret_cast<void*>(fg), fgPid, reinterpret_cast<void*>(ownerHwnd),
              probe.uiaFocusedPid, probe.uiaFocusedIsPassword ? 1 : 0, probe.focusedPinBox ? 1 : 0);

    if (!uiaConfirmedFocus && !(fgRelated && probe.focusedPinBox)) {
        LogBroker("Inject aborted: PIN input box does not hold keyboard focus");
        return false;
    }

    const HWND baselineFg = GetForegroundWindow();

    for (size_t i = 0; i < len; ++i) {
        HWND curFg = GetForegroundWindow();
        if (!IsTrustedCredentialBrokerWindow(targetHwnd) ||
            (curFg != baselineFg && !IsForegroundRelatedToBroker(targetHwnd, brokerPid, ownerHwnd, rootOwnerHwnd))) {
            LogBroker("Inject stopped early at idx=%zu (dialog closed or focus left)", i);
            return (i > 0 && !IsWindowVisible(targetHwnd));
        }
        if (!SendSingleCharInput(pin[i])) {
            return false;
        }
        Sleep(12);
    }

    // Numeric Windows Hello PIN auto-submits on final digit; wait up to 240ms to check.
    for (int w = 0; w < 8; ++w) {
        Sleep(28);
        if (!IsWindow(targetHwnd) || !IsWindowVisible(targetHwnd)) {
            LogBroker("Dialog auto-submitted and closed cleanly!");
            return true;
        }
    }

    // Fallback for alphanumeric PINs that require pressing Enter to submit.
    HWND afterFg = GetForegroundWindow();
    if (IsTrustedCredentialBrokerWindow(targetHwnd) &&
        (afterFg == baselineFg || IsForegroundRelatedToBroker(targetHwnd, brokerPid, ownerHwnd, rootOwnerHwnd))) {
        LogBroker("Dialog still open after digits -> sending Enter key");
        SendEnterKey();
    }
    return true;
}

bool EnsureProviderDllLoaded(ProviderDllExports& outApi) noexcept {
    std::lock_guard<std::mutex> lock(g_dllMutex);
    if (g_provider.hDll) {
        outApi = g_provider;
        return true;
    }

    HMODULE hDll = LoadLibraryExW(kProviderDllPath, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!hDll) {
        LogBroker("Failed to load FaceCredentialProvider.dll (err=%lu)", GetLastError());
        return false;
    }

    ProviderDllExports api{};
    api.hDll          = hDll;
    api.hudStart      = reinterpret_cast<FnHudStart>(GetProcAddress(hDll, "FaceIdHudStart"));
    api.hudFinish     = reinterpret_cast<FnHudFinish>(GetProcAddress(hDll, "FaceIdHudFinish"));
    api.hudAbort      = reinterpret_cast<FnHudAbort>(GetProcAddress(hDll, "FaceIdHudAbort"));
    api.verifyConsent = reinterpret_cast<FnVerifyFaceConsent>(GetProcAddress(hDll, "NativeVerifyFaceConsent"));
    api.decryptPin    = reinterpret_cast<FnDecryptVaultPinW>(GetProcAddress(hDll, "NativeDecryptVaultPinW"));

    if (!api.hudStart || !api.hudFinish || !api.hudAbort || !api.verifyConsent || !api.decryptPin) {
        LogBroker("Missing required exports in FaceCredentialProvider.dll");
        FreeLibrary(hDll);
        return false;
    }

    // Keep lightweight FaceCredentialProvider.dll mapped across scans so third-party hooks
    // (e.g. RTSSHooks64.dll / USER32 callbacks) never hit an unmapped DLL base on Scan #2..#N.
    // Heavy ONNX Runtime (onnxruntime.dll + 4 models) and MfWebcam still unload 100% after each scan!
    g_provider = api;
    outApi = api;
    return true;
}

void UnloadProviderDllOnExit() noexcept {
    std::lock_guard<std::mutex> lock(g_dllMutex);
    if (g_provider.hDll) {
        FreeLibrary(g_provider.hDll);
        g_provider = ProviderDllExports{};
    }
}

void HandleConsentWindowWorker(HWND targetHwnd) {
    struct ScanResetGuard {
        ~ScanResetGuard() {
            g_lastScanEndTick = GetTickCount64();
            g_scanActive.store(false, std::memory_order_release);
            TrimProcessMemory();
        }
    } guard;

    if (!FileExists(kPinVaultPath) || !FileExists(kEmbeddingsPath) || !FileExists(kProviderDllPath)) {
        LogBroker("Skipping consent prompt: vault PIN or face embeddings missing");
        return;
    }

    // Poll UIA for up to 5000ms while XAML & NGC/TPM finish inflating the PIN PasswordBox.
    ConsentDialogProbe probe{};
    const ULONGLONG pollStart = GetTickCount64();
    const ULONGLONG waitDeadline = pollStart + 5000ULL;
    while (GetTickCount64() < waitDeadline) {
        if (g_shuttingDown.load(std::memory_order_acquire) || !IsTrustedCredentialBrokerWindow(targetHwnd)) {
            return;
        }
        probe = InspectCredentialDialogUia(targetHwnd, false);
        if (probe.isPinConsentDialog) {
            break;
        }
        // If XAML already populated plain-text username fields (e.g. SMB/RDP credential prompt), exit early.
        if (probe.plainEditCount > 0) {
            LogBroker("Skipping non-PIN credential prompt (plainEdits=%d secretEdits=%d)",
                      probe.plainEditCount, probe.secretEditCount);
            return;
        }
        Sleep((GetTickCount64() - pollStart < 500ULL) ? 20 : 40);
    }

    if (!probe.isPinConsentDialog) {
        LogBroker("Dialog did not match PIN consent layout (elems=%d secret=%d plain=%d marker=%d)",
                  probe.totalElements, probe.secretEditCount, probe.plainEditCount,
                  probe.hasPinMarker ? 1 : 0);
        return;
    }

    ProviderDllExports api{};
    if (!EnsureProviderDllLoaded(api)) {
        return;
    }

    LogBroker("Consent PIN prompt detected (hwnd=%p) -> starting Dynamic Island & Face ID",
              reinterpret_cast<void*>(targetHwnd));

    void* hud = api.hudStart();

    BOOL cancelled = FALSE;
    BOOL isReal = FALSE;
    float similarity = 0.0f;
    DWORD elapsedMs = 0;
    BOOL matched = api.verifyConsent(targetHwnd, 10, 2400, &cancelled, &similarity, &isReal, &elapsedMs);

    LogBroker("Scan finished: matched=%d cancelled=%d sim=%.3f real=%d elapsed=%lums",
              matched ? 1 : 0, cancelled ? 1 : 0, similarity, isReal ? 1 : 0, elapsedMs);

    if (cancelled || g_shuttingDown.load(std::memory_order_acquire)) {
        api.hudAbort(hud);
        return;
    }

    if (matched) {
        g_lastFailedHwnd = nullptr;
        g_lastSucceededHwnd = targetHwnd;
        wchar_t pinBuf[128]{};
        BOOL gotPin = api.decryptPin(pinBuf, 128);

        // Animate green checkmark concurrently while injecting PIN so browser autofills immediately!
        FnHudFinish fnFinish = api.hudFinish;
        std::thread hudFinishThread([fnFinish, hud]() {
            fnFinish(hud, TRUE);
        });

        if (gotPin) {
            size_t pinLen = std::wcslen(pinBuf);
            bool injected = InjectPinToVerifiedBroker(targetHwnd, pinBuf, pinLen);
            LogBroker("PIN auto-fill result=%d", injected ? 1 : 0);
            if (!injected) {
                g_lastSucceededHwnd = nullptr;
                g_lastFailedHwnd = targetHwnd;
            }
        } else {
            LogBroker("Failed to decrypt pin.dpapi");
            g_lastSucceededHwnd = nullptr;
        }
        SecureZeroMemory(pinBuf, sizeof(pinBuf));

        if (hudFinishThread.joinable()) {
            hudFinishThread.join();
        }
    } else {
        g_lastFailedHwnd = targetHwnd;
        api.hudFinish(hud, FALSE);
    }
}

void CALLBACK WinEventCallback(HWINEVENTHOOK,
                               DWORD event,
                               HWND hwnd,
                               LONG idObject,
                               LONG idChild,
                               DWORD,
                               DWORD) {
    if (idObject != OBJID_WINDOW || idChild != CHILDID_SELF || !hwnd) {
        return;
    }
    if (g_scanActive.load(std::memory_order_acquire) || g_shuttingDown.load(std::memory_order_acquire)) {
        return;
    }

    HWND root = GetAncestor(hwnd, GA_ROOT);
    if (!root) root = hwnd;

    // Ultra-fast class filter (< 1 us) — ignores 99.999% of desktop windows with zero overhead
    wchar_t cls[64]{};
    if (GetClassNameW(root, cls, 64) <= 0 || std::wcscmp(cls, kTargetDialogCls) != 0) {
        return;
    }
    if (!IsWindowVisible(root)) {
        return;
    }

    // Clear stale tracked HWNDs once those dialogs have closed
    if (g_lastFailedHwnd && (!IsWindow(g_lastFailedHwnd) || !IsWindowVisible(g_lastFailedHwnd))) {
        g_lastFailedHwnd = nullptr;
    }
    if (g_lastSucceededHwnd && (!IsWindow(g_lastSucceededHwnd) || !IsWindowVisible(g_lastSucceededHwnd))) {
        g_lastSucceededHwnd = nullptr;
    }

    if (root == g_lastSucceededHwnd) {
        return;
    }

    ULONGLONG now = GetTickCount64();
    if (root == g_lastFailedHwnd) {
        // Only retry the same open dialog if the user switched back to it after >= 2.5s
        if (event != EVENT_SYSTEM_FOREGROUND || (now - g_lastScanEndTick < 2500ULL)) {
            return;
        }
    } else if (now - g_lastScanEndTick < 350ULL) {
        return;
    }

    if (g_msgHwnd) {
        PostMessageW(g_msgHwnd, WM_APP_CONSENT_CANDIDATE, reinterpret_cast<WPARAM>(root), 0);
    }
}

LRESULT CALLBACK BrokerMsgWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_APP_CONSENT_CANDIDATE: {
            HWND target = reinterpret_cast<HWND>(wParam);
            if (!g_scanActive.load(std::memory_order_acquire) &&
                IsTrustedCredentialBrokerWindow(target)) {
                bool expected = false;
                if (g_scanActive.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                    std::thread(HandleConsentWindowWorker, target).detach();
                }
            }
            return 0;
        }
        case WM_CLOSE:
            g_shuttingDown.store(true, std::memory_order_release);
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            g_shuttingDown.store(true, std::memory_order_release);
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

bool StopExistingBrokerInstance() noexcept {
    HWND existing = FindWindowExW(HWND_MESSAGE, nullptr, kBrokerWndClass, nullptr);
    if (!existing) return false;
    PostMessageW(existing, WM_CLOSE, 0, 0);
    for (int i = 0; i < 40; ++i) {
        Sleep(25);
        if (!FindWindowExW(HWND_MESSAGE, nullptr, kBrokerWndClass, nullptr)) {
            return true;
        }
    }
    return true;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv && argc >= 2) {
        std::wstring arg1 = argv[1];
        LocalFree(argv);
        if (arg1 == L"--stop") {
            StopExistingBrokerInstance();
            return 0;
        }
    } else if (argv) {
        LocalFree(argv);
    }

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    InitExpectedBrokerPath();

    HANDLE hMutex = CreateMutexW(nullptr, TRUE, kMutexName);
    if (!hMutex || GetLastError() == ERROR_ALREADY_EXISTS) {
        if (hMutex) CloseHandle(hMutex);
        return 0;
    }

    WNDCLASSEXW wc{};
    wc.cbSize        = sizeof(wc);
    wc.lpfnWndProc   = BrokerMsgWndProc;
    wc.hInstance     = hInst;
    wc.lpszClassName = kBrokerWndClass;
    RegisterClassExW(&wc);

    g_msgHwnd = CreateWindowExW(0, kBrokerWndClass, L"FaceUnlockConsentBroker",
                                0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    if (!g_msgHwnd) {
        ReleaseMutex(hMutex);
        CloseHandle(hMutex);
        return 1;
    }

    HWINEVENTHOOK hookFg = SetWinEventHook(
        EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND,
        nullptr, WinEventCallback, 0, 0,
        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);

    HWINEVENTHOOK hookShow = SetWinEventHook(
        EVENT_OBJECT_SHOW, EVENT_OBJECT_SHOW,
        nullptr, WinEventCallback, 0, 0,
        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);

    HWINEVENTHOOK hookUncloak = SetWinEventHook(
        EVENT_OBJECT_UNCLOAKED, EVENT_OBJECT_UNCLOAKED,
        nullptr, WinEventCallback, 0, 0,
        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);

    LogBroker("FaceIdConsentBroker v2 started (0%% CPU multi-scan immortal mode)");
    TrimProcessMemory();

    HWND initialFg = GetForegroundWindow();
    if (initialFg && IsTrustedCredentialBrokerWindow(initialFg)) {
        PostMessageW(g_msgHwnd, WM_APP_CONSENT_CANDIDATE, reinterpret_cast<WPARAM>(initialFg), 0);
    }

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    if (hookUncloak) UnhookWinEvent(hookUncloak);
    if (hookShow)    UnhookWinEvent(hookShow);
    if (hookFg)      UnhookWinEvent(hookFg);

    // Wait briefly if a scan thread is finishing cleanup
    for (int i = 0; i < 80 && g_scanActive.load(std::memory_order_acquire); ++i) {
        Sleep(25);
    }

    UnloadProviderDllOnExit();
    LogBroker("FaceIdConsentBroker stopped cleanly");
    ReleaseMutex(hMutex);
    CloseHandle(hMutex);
    return 0;
}
