#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <windows.h>
#include <commctrl.h>
#include <shellapi.h>

#include "FaceIdHud.h"
#include "NativeFaceEngine.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int IDC_BTN_TEST_FACE     = 1001;
constexpr int IDC_BTN_ENROLL_CAM    = 1002;
constexpr int IDC_BTN_TOGGLE_LOCK   = 1004;
constexpr int IDC_EDIT_USER         = 1010;
constexpr int IDC_EDIT_DOM          = 1011;
constexpr int IDC_EDIT_PASS         = 1012;
constexpr int IDC_CHK_SHOW_PASS     = 1013;
constexpr int IDC_BTN_SAVE_PASS     = 1014;
constexpr int IDC_EDIT_PIN          = 1020;
constexpr int IDC_CHK_SHOW_PIN      = 1021;
constexpr int IDC_BTN_SAVE_PIN      = 1022;
constexpr int IDC_BTN_TOGGLE_BROKER = 1023;

constexpr UINT WM_APP_UPDATE_STATUS = WM_APP + 10;
constexpr UINT WM_APP_ACTION_DONE   = WM_APP + 11;

constexpr wchar_t kProviderRegKey[] =
    L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Authentication\\Credential Providers\\{F8A0B4D9-3C7F-4B0A-9E21-8C1B1E2B7C10}";
constexpr wchar_t kDllPath[] =
    L"C:\\ProgramData\\FaceUnlock\\bin\\FaceCredentialProvider.dll";
constexpr wchar_t kBrokerExePath[] =
    L"C:\\ProgramData\\FaceUnlock\\bin\\FaceIdConsentBroker.exe";
constexpr wchar_t kBrokerMsgWndClass[] =
    L"FaceUnlockConsentBrokerMsgWnd";
constexpr wchar_t kBrokerTaskName[] =
    L"FaceUnlockConsentBroker";

struct AppState {
    HWND hwndMain = nullptr;
    HWND lblSummary = nullptr;
    HWND lblResult = nullptr;
    HWND editDomain = nullptr;
    HWND editUser = nullptr;
    HWND editPass = nullptr;
    HWND chkShowPass = nullptr;
    HWND editPin = nullptr;
    HWND chkShowPin = nullptr;
    HWND btnTest = nullptr;
    HWND btnEnroll = nullptr;
    HWND btnSavePass = nullptr;
    HWND btnToggleLock = nullptr;
    HWND btnSavePin = nullptr;
    HWND btnToggleBroker = nullptr;
    HFONT fontTitle = nullptr;
    HFONT fontBody = nullptr;
    HFONT fontBold = nullptr;
    bool busy = false;
};

AppState g_app{};

bool IsAdminElevated() {
    BOOL isAdmin = FALSE;
    PSID adminGroup = nullptr;
    SID_IDENTIFIER_AUTHORITY ntAuthority = SECURITY_NT_AUTHORITY;
    if (AllocateAndInitializeSid(&ntAuthority, 2, SECURITY_BUILTIN_DOMAIN_RID,
                                 DOMAIN_ALIAS_RID_ADMINS, 0, 0, 0, 0, 0, 0, &adminGroup)) {
        CheckTokenMembership(nullptr, adminGroup, &isAdmin);
        FreeSid(adminGroup);
    }
    return isAdmin != FALSE;
}

bool IsProviderRegistered() {
    HKEY hKey = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, kProviderRegKey, 0, KEY_READ, &hKey) == ERROR_SUCCESS) {
        RegCloseKey(hKey);
        return true;
    }
    return false;
}

bool RunHiddenCommand(std::wstring cmdLine, DWORD& exitCodeOut) {
    exitCodeOut = 1;
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};

    if (!CreateProcessW(nullptr, cmdLine.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return false;
    }
    WaitForSingleObject(pi.hProcess, 8000);
    GetExitCodeProcess(pi.hProcess, &exitCodeOut);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

bool IsConsentBrokerRunning() {
    return FindWindowExW(HWND_MESSAGE, nullptr, kBrokerMsgWndClass, nullptr) != nullptr;
}

bool IsConsentBrokerTaskRegistered() {
    DWORD code = 1;
    std::wstring cmd = std::wstring(L"schtasks.exe /Query /TN \"") + kBrokerTaskName + L"\"";
    return RunHiddenCommand(cmd, code) && code == 0;
}

void StopConsentBrokerProcess() {
    HWND existing = FindWindowExW(HWND_MESSAGE, nullptr, kBrokerMsgWndClass, nullptr);
    if (!existing) return;
    PostMessageW(existing, WM_CLOSE, 0, 0);
    for (int i = 0; i < 30; ++i) {
        Sleep(25);
        if (!FindWindowExW(HWND_MESSAGE, nullptr, kBrokerMsgWndClass, nullptr)) {
            break;
        }
    }
}

bool EnsureBrokerBinaryInstalled() {
    if (std::filesystem::exists(kBrokerExePath)) {
        return true;
    }
    wchar_t selfPath[MAX_PATH]{};
    GetModuleFileNameW(nullptr, selfPath, MAX_PATH);
    std::filesystem::path baseDir = std::filesystem::path(selfPath).parent_path();

    std::filesystem::path candidates[2] = {
        baseDir / L"dist" / L"FaceIdConsentBroker.exe",
        baseDir / L"FaceIdConsentBroker.exe"
    };

    std::error_code ec;
    for (const auto& src : candidates) {
        if (std::filesystem::exists(src, ec)) {
            std::filesystem::create_directories(std::filesystem::path(kBrokerExePath).parent_path(), ec);
            std::filesystem::copy_file(src, kBrokerExePath,
                                       std::filesystem::copy_options::overwrite_existing, ec);
            if (!ec && std::filesystem::exists(kBrokerExePath)) {
                return true;
            }
        }
    }
    return false;
}

bool StartConsentBrokerProcess() {
    if (!EnsureBrokerBinaryInstalled()) {
        return false;
    }
    if (IsConsentBrokerRunning()) {
        return true;
    }

    std::wstring cmd = std::wstring(L"\"") + kBrokerExePath + L"\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};

    if (!CreateProcessW(kBrokerExePath, cmd.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    for (int i = 0; i < 25; ++i) {
        Sleep(20);
        if (IsConsentBrokerRunning()) {
            return true;
        }
    }
    return IsConsentBrokerRunning();
}

bool EnableConsentBrokerAutostartAndRun(std::wstring& errOut) {
    if (!EnsureBrokerBinaryInstalled()) {
        errOut = L"Không tìm thấy FaceIdConsentBroker.exe trong C:\\ProgramData\\FaceUnlock\\bin.";
        return false;
    }

    const std::wstring xmlContent =
        L"<?xml version=\"1.0\" encoding=\"UTF-16\"?>\r\n"
        L"<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\r\n"
        L"  <Triggers>\r\n"
        L"    <LogonTrigger>\r\n"
        L"      <Enabled>true</Enabled>\r\n"
        L"    </LogonTrigger>\r\n"
        L"  </Triggers>\r\n"
        L"  <Principals>\r\n"
        L"    <Principal id=\"Author\">\r\n"
        L"      <GroupId>S-1-5-32-544</GroupId>\r\n"
        L"      <RunLevel>HighestAvailable</RunLevel>\r\n"
        L"    </Principal>\r\n"
        L"  </Principals>\r\n"
        L"  <Settings>\r\n"
        L"    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\r\n"
        L"    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\r\n"
        L"    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\r\n"
        L"    <AllowHardTerminate>true</AllowHardTerminate>\r\n"
        L"    <StartWhenAvailable>true</StartWhenAvailable>\r\n"
        L"    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\r\n"
        L"    <AllowStartOnDemand>true</AllowStartOnDemand>\r\n"
        L"    <Enabled>true</Enabled>\r\n"
        L"    <Hidden>false</Hidden>\r\n"
        L"    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\r\n"
        L"    <Priority>5</Priority>\r\n"
        L"    <RestartOnFailure>\r\n"
        L"      <Interval>PT1M</Interval>\r\n"
        L"      <Count>999</Count>\r\n"
        L"    </RestartOnFailure>\r\n"
        L"  </Settings>\r\n"
        L"  <Actions Context=\"Author\">\r\n"
        L"    <Exec>\r\n"
        L"      <Command>C:\\ProgramData\\FaceUnlock\\bin\\FaceIdConsentBroker.exe</Command>\r\n"
        L"    </Exec>\r\n"
        L"  </Actions>\r\n"
        L"</Task>\r\n";

    wchar_t tempDir[MAX_PATH]{};
    GetTempPathW(MAX_PATH, tempDir);
    std::filesystem::path xmlPath = std::filesystem::path(tempDir) / L"FaceUnlockConsentBrokerTask.xml";

    {
        std::ofstream f(xmlPath, std::ios::binary | std::ios::trunc);
        if (!f) {
            errOut = L"Không thể tạo file cấu hình tạm cho Task Scheduler.";
            return false;
        }
        const unsigned char bom[2] = { 0xFF, 0xFE };
        f.write(reinterpret_cast<const char*>(bom), 2);
        f.write(reinterpret_cast<const char*>(xmlContent.data()),
                static_cast<std::streamsize>(xmlContent.size() * sizeof(wchar_t)));
    }

    DWORD exitCode = 1;
    std::wstring cmd = std::wstring(L"schtasks.exe /Create /TN \"") + kBrokerTaskName +
                       L"\" /XML \"" + xmlPath.wstring() + L"\" /F";
    bool taskOk = RunHiddenCommand(cmd, exitCode) && (exitCode == 0);

    std::error_code ec;
    std::filesystem::remove(xmlPath, ec);

    if (!taskOk) {
        errOut = L"Không thể đăng ký Scheduled Task (cần quyền Administrator).";
        return false;
    }

    StopConsentBrokerProcess();
    if (!StartConsentBrokerProcess()) {
        errOut = L"Đã đăng ký khởi động cùng Windows nhưng không thể bật tiến trình ngay.";
        return false;
    }
    return true;
}

void DisableAndStopConsentBroker() {
    StopConsentBrokerProcess();
    DWORD exitCode = 0;
    std::wstring cmd = std::wstring(L"schtasks.exe /Delete /TN \"") + kBrokerTaskName + L"\" /F";
    RunHiddenCommand(cmd, exitCode);
}

std::wstring DetectMsaEmail() {
    HKEY hKey = nullptr;
    const wchar_t* sub = L"Software\\Microsoft\\IdentityCRL\\UserExtendedProperties";
    if (RegOpenKeyExW(HKEY_CURRENT_USER, sub, 0, KEY_READ, &hKey) != ERROR_SUCCESS) {
        return L"";
    }
    wchar_t nameBuf[256]{};
    DWORD nameLen = 256;
    std::wstring result;
    for (DWORD idx = 0; ; ++idx) {
        nameLen = 256;
        if (RegEnumKeyExW(hKey, idx, nameBuf, &nameLen, nullptr, nullptr, nullptr, nullptr) != ERROR_SUCCESS) {
            break;
        }
        std::wstring s(nameBuf, nameLen);
        if (s.find(L'@') != std::wstring::npos) {
            result = s;
            break;
        }
    }
    RegCloseKey(hKey);
    return result;
}

bool VerifyWindowsLsaPassword(const std::wstring& domain,
                              const std::wstring& user,
                              const std::wstring& pass,
                              DWORD& outErr) {
    HANDLE hTok = nullptr;
    const wchar_t* domPtr = domain.empty() ? L"" : domain.c_str();
    if (LogonUserW(user.c_str(), domPtr, pass.c_str(),
                   LOGON32_LOGON_UNLOCK, LOGON32_PROVIDER_WINNT50, &hTok)) {
        CloseHandle(hTok);
        outErr = 0;
        return true;
    }
    if (LogonUserW(user.c_str(), domPtr, pass.c_str(),
                   LOGON32_LOGON_INTERACTIVE, LOGON32_PROVIDER_DEFAULT, &hTok)) {
        CloseHandle(hTok);
        outErr = 0;
        return true;
    }
    outErr = GetLastError();
    return false;
}

void SetControlsEnabled(bool en) {
    g_app.busy = !en;
    EnableWindow(g_app.btnTest, en ? TRUE : FALSE);
    EnableWindow(g_app.btnEnroll, en ? TRUE : FALSE);
    EnableWindow(g_app.btnSavePass, en ? TRUE : FALSE);
    EnableWindow(g_app.btnToggleLock, en ? TRUE : FALSE);
    EnableWindow(g_app.btnSavePin, en ? TRUE : FALSE);
    EnableWindow(g_app.btnToggleBroker, en ? TRUE : FALSE);
}

void RefreshDashboardText() {
    auto info = FaceUnlock::NativeQueryVaultInfo();
    bool reg = IsProviderRegistered();
    bool brokerRunning = IsConsentBrokerRunning();
    bool brokerTask = IsConsentBrokerTaskRegistered();

    const wchar_t* brokerStatus = L"ĐANG TẮT";
    if (brokerRunning && info.hasPin) {
        brokerStatus = brokerTask
            ? L"ĐANG BẬT (Event-Hook ~1.5 MB RAM, 0% CPU — Tự khởi động cùng máy)"
            : L"ĐANG BẬT (Phiên hiện tại)";
    } else if (brokerRunning && !info.hasPin) {
        brokerStatus = L"CHỜ LƯU MÃ PIN (Hãy lưu mã PIN ở khung bên dưới)";
    }

    wchar_t buf[1280]{};
    std::swprintf(
        buf, 1280,
        L"• Kiến trúc: 100%% C++20 On-Demand (Camera & ONNX tắt cứng 100%% khi nghỉ)\r\n"
        L"• Màn hình khóa Windows 11 (Win + L): %ls\r\n"
        L"• Bảng Windows Security (Cốc Cốc / Chrome / Passkey): %ls\r\n"
        L"• Khuôn mặt: %ls (%u mẫu)  |  Mật khẩu LSA: %ls  |  Mã PIN: %ls",
        reg ? L"ĐANG BẬT (Dynamic Island 120–165 FPS ProMotion)" : L"ĐANG TẮT",
        brokerStatus,
        info.hasEmbeddings ? L"SẴN SÀNG" : L"CHƯA ĐĂNG KÝ",
        info.enrolledCount,
        info.hasCredentials ? L"ĐÃ LƯU" : L"CHƯA LƯU",
        info.hasPin ? L"ĐÃ LƯU (DPAPI)" : L"CHƯA LƯU");

    SetWindowTextW(g_app.lblSummary, buf);
    SetWindowTextW(g_app.btnToggleLock,
                   reg ? L"⏸ Tạm tắt Face ID trên Màn hình khóa (Win + L)"
                       : L"▶ Bật Face ID trên Màn hình khóa (Win + L)");
    SetWindowTextW(g_app.btnToggleBroker,
                   brokerRunning
                       ? L"⏸ Tạm tắt tự động mở khóa Windows Security (Cốc Cốc / Chrome / Passkey)"
                       : L"▶ Bật tự động mở khóa Windows Security (Cốc Cốc / Chrome / Passkey)");
}

void RunLiveVerifyTestAsync() {
    SetControlsEnabled(false);
    SetWindowTextW(g_app.lblResult, L"⏳ Đang bật camera & quét Face ID (Dynamic Island 120+ FPS)...");

    std::thread([]() {
        FaceUnlock::FaceIdHud hud;
        hud.StartScanning();
        auto stats = FaceUnlock::NativeVerifyLiveCamera(6, 1200);
        hud.FinishWithResult(stats.matched);

        auto* msg = new std::wstring();
        wchar_t line[512]{};
        if (stats.matched) {
            std::swprintf(line, 512,
                          L"✅ KHỚP KHUÔN MẶT THÀNH CÔNG!  |  Độ tương đồng: %.1f%%  |  Liveness: Thật (%.2f)  |  Tổng thời gian: %.0f ms (Camera đã tắt)",
                          stats.bestSimilarity * 100.0f, stats.realScore, stats.elapsedMs);
        } else {
            std::swprintf(line, 512,
                          L"❌ KHÔNG KHỚP (%hs)  |  Độ tương đồng cao nhất: %.1f%%  |  Thời gian: %.0f ms (Camera đã tắt)",
                          stats.error.c_str(), stats.bestSimilarity * 100.0f, stats.elapsedMs);
        }
        *msg = line;
        PostMessageW(g_app.hwndMain, WM_APP_ACTION_DONE, 0, reinterpret_cast<LPARAM>(msg));
    }).detach();
}

void RunWebcamEnrollAsync() {
    SetControlsEnabled(false);
    SetWindowTextW(g_app.lblResult, L"📷 Hãy nhìn thẳng và xoay nhẹ mặt trước camera (0/15 mẫu)...");

    std::thread([]() {
        uint32_t count = 0;
        std::string err;

        auto cb = [](uint32_t captured, uint32_t target, const uint8_t*, int, int,
                     const FaceUnlock::FaceBox5* face, void*) {
            auto* statusText = new std::wstring();
            wchar_t tmp[256]{};
            std::swprintf(tmp, 256,
                          L"📷 Đang thu thập mẫu khuôn mặt C++20: %u/%u mẫu %ls",
                          captured, target,
                          face ? L"(Đã thấy khuôn mặt - giữ nguyên / xoay rất nhẹ)" : L"(Chưa thấy khuôn mặt...)");
            *statusText = tmp;
            PostMessageW(g_app.hwndMain, WM_APP_UPDATE_STATUS, 0, reinterpret_cast<LPARAM>(statusText));
        };

        bool ok = FaceUnlock::NativeEnrollFromWebcam(15, 0.45f, true, cb, nullptr, count, err);
        auto* doneMsg = new std::wstring();
        wchar_t line[384]{};
        if (ok) {
            std::swprintf(line, 384,
                          L"✅ Đã đăng ký mới %u mẫu khuôn mặt vào embeddings.bin thành công! Camera đã tắt hoàn toàn.",
                          count);
        } else {
            std::swprintf(line, 384, L"❌ Đăng ký khuôn mặt thất bại: %hs (Camera đã tắt).", err.c_str());
        }
        *doneMsg = line;
        PostMessageW(g_app.hwndMain, WM_APP_ACTION_DONE, 1, reinterpret_cast<LPARAM>(doneMsg));
    }).detach();
}

void OnSavePasswordClicked(HWND hwnd) {
    wchar_t domBuf[256]{}, userBuf[256]{}, passBuf[256]{};
    GetWindowTextW(g_app.editDomain, domBuf, 256);
    GetWindowTextW(g_app.editUser, userBuf, 256);
    GetWindowTextW(g_app.editPass, passBuf, 256);

    std::wstring dom(domBuf), usr(userBuf), pw(passBuf);
    SecureZeroMemory(passBuf, sizeof(passBuf));

    if (usr.empty() || pw.empty()) {
        MessageBoxW(hwnd, L"Vui lòng nhập đầy đủ Tài khoản và Mật khẩu (không nhập mã PIN ở ô này).",
                    L"Thiếu thông tin", MB_ICONWARNING | MB_OK);
        if (!pw.empty()) SecureZeroMemory(pw.data(), pw.size() * sizeof(wchar_t));
        return;
    }

    SetWindowTextW(g_app.lblResult, L"⏳ Đang xác thực thử mật khẩu trực tiếp với Windows LSA...");
    UpdateWindow(hwnd);

    DWORD winErr = 0;
    bool verified = VerifyWindowsLsaPassword(dom, usr, pw, winErr);
    if (!verified && dom == L"MicrosoftAccount") {
        if (VerifyWindowsLsaPassword(L"", usr, pw, winErr)) {
            dom = L"";
            verified = true;
        }
    }

    if (!verified) {
        wchar_t msg[640]{};
        std::swprintf(msg, 640,
                      L"Windows LSA từ chối mật khẩu (Mã lỗi %lu).\n\n"
                      L"• Lưu ý ô này nhập MẬT KHẨU chữ+số của tài khoản Microsoft/Windows (mã PIN nhập ở khung phía dưới).\n"
                      L"• Bạn có muốn lưu bắt buộc vào Vault không?",
                      winErr);
        int ans = MessageBoxW(hwnd, msg, L"Xác thực LSA không khớp", MB_ICONWARNING | MB_YESNO);
        if (ans != IDYES) {
            SecureZeroMemory(pw.data(), pw.size() * sizeof(wchar_t));
            SetWindowTextW(g_app.lblResult, L"❌ Đã hủy lưu mật khẩu do không khớp LSA.");
            return;
        }
    }

    std::string err;
    bool saved = FaceUnlock::NativeSaveVaultCredentials(dom, usr, pw, err);
    SecureZeroMemory(pw.data(), pw.size() * sizeof(wchar_t));
    SetWindowTextW(g_app.editPass, L"");

    if (saved) {
        RefreshDashboardText();
        SetWindowTextW(g_app.lblResult,
                       verified
                           ? L"✅ Xác thực Windows LSA đúng 100% & đã mã hóa lưu vào DPAPI Vault!"
                           : L"✅ Đã mã hóa lưu vào DPAPI Vault.");
        MessageBoxW(hwnd,
                    L"Đã mã hóa DPAPI và lưu mật khẩu thành công!\nBây giờ bạn có thể bấm Win + L để mở khóa khuôn mặt ngay.",
                    L"Thành công", MB_ICONINFORMATION | MB_OK);
    } else {
        wchar_t emsg[256]{};
        std::swprintf(emsg, 256, L"Lỗi ghi DPAPI Vault (%hs). Hãy chạy bằng quyền Administrator.", err.c_str());
        MessageBoxW(hwnd, emsg, L"Lỗi", MB_ICONERROR | MB_OK);
    }
}

void OnSavePinClicked(HWND hwnd) {
    wchar_t pinBuf[128]{};
    GetWindowTextW(g_app.editPin, pinBuf, 128);
    std::wstring pin(pinBuf);
    SecureZeroMemory(pinBuf, sizeof(pinBuf));

    if (pin.size() < 4) {
        if (!pin.empty()) SecureZeroMemory(pin.data(), pin.size() * sizeof(wchar_t));
        MessageBoxW(hwnd, L"Vui lòng nhập đúng mã PIN Windows Hello của bạn (tối thiểu 4 ký tự).",
                    L"Mã PIN chưa hợp lệ", MB_ICONWARNING | MB_OK);
        return;
    }

    std::string saveErr;
    bool saved = FaceUnlock::NativeSaveVaultPin(pin, saveErr);
    SecureZeroMemory(pin.data(), pin.size() * sizeof(wchar_t));
    SetWindowTextW(g_app.editPin, L"");

    if (!saved) {
        wchar_t emsg[256]{};
        std::swprintf(emsg, 256, L"Không thể mã hóa DPAPI mã PIN (%hs). Hãy chạy bằng quyền Administrator.", saveErr.c_str());
        MessageBoxW(hwnd, emsg, L"Lỗi", MB_ICONERROR | MB_OK);
        return;
    }

    std::wstring brokerErr;
    bool started = EnableConsentBrokerAutostartAndRun(brokerErr);
    RefreshDashboardText();

    if (started) {
        SetWindowTextW(g_app.lblResult,
                       L"✅ Đã mã hóa PIN vào DPAPI & bật tự động Face ID cho bảng Windows Security (Cốc Cốc / Chrome / Passkey)!");
        MessageBoxW(hwnd,
                    L"Đã mã hóa DPAPI mã PIN và kích hoạt tự động mở khóa Windows Security thành công!\n\n"
                    L"• Tiến trình lắng nghe ngủ đông 0% CPU (~1.5 MB RAM), tắt cứng camera 100% khi nghỉ.\n"
                    L"• Bây giờ khi Cốc Cốc / Chrome / Edge hiện bảng \"Making sure it's you\", Dynamic Island sẽ tự bung ra quét mặt và điền PIN ngay lập tức!",
                    L"Hoàn tất", MB_ICONINFORMATION | MB_OK);
    } else {
        SetWindowTextW(g_app.lblResult, brokerErr.c_str());
        MessageBoxW(hwnd, brokerErr.c_str(), L"Cảnh báo", MB_ICONWARNING | MB_OK);
    }
}

void OnToggleBrokerClicked(HWND hwnd) {
    if (IsConsentBrokerRunning()) {
        DisableAndStopConsentBroker();
        RefreshDashboardText();
        SetWindowTextW(g_app.lblResult, L"⏸ Đã tắt tự động mở khóa bảng Windows Security.");
        return;
    }

    auto info = FaceUnlock::NativeQueryVaultInfo();
    if (!info.hasPin) {
        MessageBoxW(hwnd,
                    L"Bạn chưa lưu mã PIN Windows Hello!\nHãy nhập mã PIN vào ô \"Mã PIN Windows\" rồi bấm [✅ Lưu PIN & Bật tự động].",
                    L"Chưa có mã PIN trong DPAPI Vault", MB_ICONINFORMATION | MB_OK);
        SetFocus(g_app.editPin);
        return;
    }

    std::wstring err;
    if (EnableConsentBrokerAutostartAndRun(err)) {
        RefreshDashboardText();
        SetWindowTextW(g_app.lblResult,
                       L"✅ Đã bật tự động mở khóa Face ID cho bảng Windows Security (Cốc Cốc / Chrome / Passkey)!");
    } else {
        MessageBoxW(hwnd, err.c_str(), L"Lỗi", MB_ICONERROR | MB_OK);
    }
}

void OnToggleProviderClicked(HWND hwnd) {
    HMODULE hDll = LoadLibraryExW(kDllPath, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!hDll) {
        MessageBoxW(hwnd, L"Không tìm thấy FaceCredentialProvider.dll!", L"Lỗi", MB_ICONERROR | MB_OK);
        return;
    }
    using RegFn = HRESULT(STDAPICALLTYPE*)();
    bool currentlyReg = IsProviderRegistered();
    auto fn = reinterpret_cast<RegFn>(GetProcAddress(
        hDll, currentlyReg ? "DllUnregisterServer" : "DllRegisterServer"));
    HRESULT hr = fn ? fn() : E_FAIL;
    FreeLibrary(hDll);

    if (SUCCEEDED(hr)) {
        RefreshDashboardText();
        SetWindowTextW(g_app.lblResult,
                       currentlyReg
                           ? L"⏸ Đã tạm tắt Face ID trên màn hình khóa."
                           : L"✅ Đã bật Face ID trên màn hình khóa Windows 11!");
    } else {
        MessageBoxW(hwnd, L"Không thể cập nhật Registry (cần quyền Administrator).", L"Lỗi", MB_ICONERROR | MB_OK);
    }
}

LRESULT CALLBACK MainWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE: {
            g_app.fontTitle = CreateFontW(-21, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
                                          DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                          CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
            g_app.fontBold  = CreateFontW(-14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                          DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                          CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
            g_app.fontBody  = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                          DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                          CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");

            HWND hHeader = CreateWindowExW(0, L"STATIC",
                L"⚡ Windows 11 Face ID — Bản 100% C++20 Native (Dynamic Island 165Hz)",
                WS_CHILD | WS_VISIBLE, 22, 16, 610, 30, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(hHeader, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontTitle), TRUE);

            g_app.lblSummary = CreateWindowExW(WS_EX_CLIENTEDGE, L"STATIC", L"",
                WS_CHILD | WS_VISIBLE | SS_LEFT, 22, 52, 610, 98, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(g_app.lblSummary, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            g_app.btnTest = CreateWindowExW(0, L"BUTTON",
                L"📸 Quét thử Face ID ngay (Dynamic Island 120+ FPS)",
                WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 22, 162, 298, 40,
                hwnd, reinterpret_cast<HMENU>(IDC_BTN_TEST_FACE), nullptr, nullptr);
            SendMessageW(g_app.btnTest, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBold), TRUE);

            g_app.btnEnroll = CreateWindowExW(0, L"BUTTON",
                L"🧑 Quét & Đăng ký lại 15 mẫu mặt (C++)",
                WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 334, 162, 298, 40,
                hwnd, reinterpret_cast<HMENU>(IDC_BTN_ENROLL_CAM), nullptr, nullptr);
            SendMessageW(g_app.btnEnroll, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBold), TRUE);

            g_app.btnToggleLock = CreateWindowExW(0, L"BUTTON", L"",
                WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 22, 210, 610, 34,
                hwnd, reinterpret_cast<HMENU>(IDC_BTN_TOGGLE_LOCK), nullptr, nullptr);
            SendMessageW(g_app.btnToggleLock, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            // Lock Screen LSA Credentials section
            HWND grpCred = CreateWindowExW(0, L"BUTTON",
                L"🔑 Mật khẩu Mở khóa Màn hình khóa (Kiểm tra LSA & Mã hóa DPAPI)",
                WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 22, 256, 610, 142, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(grpCred, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBold), TRUE);

            auto info = FaceUnlock::NativeQueryVaultInfo();
            std::wstring msa = DetectMsaEmail();
            wchar_t localUserBuf[256]{};
            DWORD localUserLen = 256;
            std::wstring fallbackUser = L"User";
            if (GetUserNameW(localUserBuf, &localUserLen) && localUserBuf[0] != L'\0') {
                fallbackUser = localUserBuf;
            }
            std::wstring initDom = info.hasCredentials ? info.domain : (!msa.empty() ? L"MicrosoftAccount" : L".");
            std::wstring initUsr = info.hasCredentials ? info.username : (!msa.empty() ? msa : fallbackUser);

            HWND lDom = CreateWindowExW(0, L"STATIC", L"Domain:", WS_CHILD | WS_VISIBLE,
                                        38, 286, 68, 24, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(lDom, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);
            g_app.editDomain = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", initDom.c_str(),
                                               WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                               110, 283, 165, 26, hwnd, reinterpret_cast<HMENU>(IDC_EDIT_DOM), nullptr, nullptr);
            SendMessageW(g_app.editDomain, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            HWND lUsr = CreateWindowExW(0, L"STATIC", L"Tài khoản:", WS_CHILD | WS_VISIBLE,
                                        290, 286, 75, 24, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(lUsr, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);
            g_app.editUser = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", initUsr.c_str(),
                                             WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
                                             368, 283, 246, 26, hwnd, reinterpret_cast<HMENU>(IDC_EDIT_USER), nullptr, nullptr);
            SendMessageW(g_app.editUser, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            HWND lPw = CreateWindowExW(0, L"STATIC", L"Mật khẩu:", WS_CHILD | WS_VISIBLE,
                                       38, 324, 68, 24, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(lPw, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);
            g_app.editPass = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                             WS_CHILD | WS_VISIBLE | ES_PASSWORD | ES_AUTOHSCROLL,
                                             110, 321, 304, 26, hwnd, reinterpret_cast<HMENU>(IDC_EDIT_PASS), nullptr, nullptr);
            SendMessageW(g_app.editPass, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            g_app.btnSavePass = CreateWindowExW(0, L"BUTTON", L"✅ Kiểm tra & Lưu",
                                                WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                                426, 319, 188, 30,
                                                hwnd, reinterpret_cast<HMENU>(IDC_BTN_SAVE_PASS), nullptr, nullptr);
            SendMessageW(g_app.btnSavePass, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBold), TRUE);

            g_app.chkShowPass = CreateWindowExW(0, L"BUTTON", L"Hiện mật khẩu (không nhập mã PIN ở ô này)",
                                                WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
                                                110, 354, 340, 24,
                                                hwnd, reinterpret_cast<HMENU>(IDC_CHK_SHOW_PASS), nullptr, nullptr);
            SendMessageW(g_app.chkShowPass, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            // Windows Security ("Making sure it's you") Consent Broker section
            HWND grpPin = CreateWindowExW(0, L"BUTTON",
                L"🛡️ Mở khóa bảng Windows Security (\"Making sure it's you\" — Cốc Cốc / Chrome / Passkey)",
                WS_CHILD | WS_VISIBLE | BS_GROUPBOX, 22, 410, 610, 152, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(grpPin, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBold), TRUE);

            HWND lPin = CreateWindowExW(0, L"STATIC", L"Mã PIN Windows:", WS_CHILD | WS_VISIBLE,
                                        38, 442, 112, 24, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(lPin, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            g_app.editPin = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                            WS_CHILD | WS_VISIBLE | ES_PASSWORD | ES_AUTOHSCROLL,
                                            154, 439, 250, 26, hwnd, reinterpret_cast<HMENU>(IDC_EDIT_PIN), nullptr, nullptr);
            SendMessageW(g_app.editPin, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            g_app.btnSavePin = CreateWindowExW(0, L"BUTTON", L"✅ Lưu PIN & Bật tự động",
                                               WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
                                               416, 437, 198, 30,
                                               hwnd, reinterpret_cast<HMENU>(IDC_BTN_SAVE_PIN), nullptr, nullptr);
            SendMessageW(g_app.btnSavePin, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBold), TRUE);

            g_app.chkShowPin = CreateWindowExW(0, L"BUTTON", L"Hiện mã PIN",
                                               WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX,
                                               154, 472, 125, 24,
                                               hwnd, reinterpret_cast<HMENU>(IDC_CHK_SHOW_PIN), nullptr, nullptr);
            SendMessageW(g_app.chkShowPin, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            HWND lPinHint = CreateWindowExW(0, L"STATIC",
                L"(0% CPU, ~1.5 MB RAM — tự quét & điền PIN khi trình duyệt hỏi)",
                WS_CHILD | WS_VISIBLE, 285, 475, 332, 22, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(lPinHint, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            g_app.btnToggleBroker = CreateWindowExW(0, L"BUTTON", L"",
                WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON, 38, 506, 576, 34,
                hwnd, reinterpret_cast<HMENU>(IDC_BTN_TOGGLE_BROKER), nullptr, nullptr);
            SendMessageW(g_app.btnToggleBroker, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            g_app.lblResult = CreateWindowExW(0, L"STATIC",
                L"Sẵn sàng — Camera & ONNX tắt cứng 100% khi nghỉ. Đóng cửa sổ này mọi tính năng vẫn tự động hoạt động.",
                WS_CHILD | WS_VISIBLE | SS_LEFT, 22, 574, 610, 44, hwnd, nullptr, nullptr, nullptr);
            SendMessageW(g_app.lblResult, WM_SETFONT, reinterpret_cast<WPARAM>(g_app.fontBody), TRUE);

            RefreshDashboardText();
            return 0;
        }

        case WM_COMMAND: {
            int id = LOWORD(wParam);
            if (id == IDC_BTN_TEST_FACE && !g_app.busy) {
                RunLiveVerifyTestAsync();
            } else if (id == IDC_BTN_ENROLL_CAM && !g_app.busy) {
                RunWebcamEnrollAsync();
            } else if (id == IDC_BTN_SAVE_PASS && !g_app.busy) {
                OnSavePasswordClicked(hwnd);
            } else if (id == IDC_BTN_TOGGLE_LOCK && !g_app.busy) {
                OnToggleProviderClicked(hwnd);
            } else if (id == IDC_BTN_SAVE_PIN && !g_app.busy) {
                OnSavePinClicked(hwnd);
            } else if (id == IDC_BTN_TOGGLE_BROKER && !g_app.busy) {
                OnToggleBrokerClicked(hwnd);
            } else if (id == IDC_CHK_SHOW_PASS) {
                bool show = (SendMessageW(g_app.chkShowPass, BM_GETCHECK, 0, 0) == BST_CHECKED);
                SendMessageW(g_app.editPass, EM_SETPASSWORDCHAR, show ? 0 : L'●', 0);
                InvalidateRect(g_app.editPass, nullptr, TRUE);
            } else if (id == IDC_CHK_SHOW_PIN) {
                bool show = (SendMessageW(g_app.chkShowPin, BM_GETCHECK, 0, 0) == BST_CHECKED);
                SendMessageW(g_app.editPin, EM_SETPASSWORDCHAR, show ? 0 : L'●', 0);
                InvalidateRect(g_app.editPin, nullptr, TRUE);
            }
            return 0;
        }

        case WM_APP_UPDATE_STATUS: {
            auto* s = reinterpret_cast<std::wstring*>(lParam);
            if (s) {
                SetWindowTextW(g_app.lblResult, s->c_str());
                delete s;
            }
            return 0;
        }

        case WM_APP_ACTION_DONE: {
            auto* s = reinterpret_cast<std::wstring*>(lParam);
            if (s) {
                SetWindowTextW(g_app.lblResult, s->c_str());
                delete s;
            }
            SetControlsEnabled(true);
            RefreshDashboardText();
            return 0;
        }

        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wParam);
            SetBkMode(hdc, TRANSPARENT);
            return reinterpret_cast<LRESULT>(GetSysColorBrush(COLOR_WINDOW));
        }

        case WM_DESTROY: {
            if (g_app.fontTitle) DeleteObject(g_app.fontTitle);
            if (g_app.fontBold)  DeleteObject(g_app.fontBold);
            if (g_app.fontBody)  DeleteObject(g_app.fontBody);
            PostQuitMessage(0);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

}  // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR lpCmdLine, int nCmdShow) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    // Optional CLI modes: --test-live or --enroll-dir <path>
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv && argc >= 2) {
        std::wstring arg1 = argv[1];
        if (arg1 == L"--test-live") {
            LocalFree(argv);
            auto st = FaceUnlock::NativeVerifyLiveCamera(6, 1200);
            std::printf("matched=%d face=%d real=%d sim=%.4f realScore=%.4f elapsed=%.1fms err=%s\n",
                        st.matched ? 1 : 0, st.faceDetected ? 1 : 0, st.isReal ? 1 : 0,
                        st.bestSimilarity, st.realScore, st.elapsedMs, st.error.c_str());
            return st.matched ? 0 : 1;
        }
        if (arg1 == L"--enroll-dir" && argc >= 3) {
            std::wstring dir = argv[2];
            LocalFree(argv);
            uint32_t cnt = 0;
            std::string err;
            bool ok = FaceUnlock::NativeBuildEnrollmentFromDir(dir, cnt, 0.45f, true, err);
            std::printf("enroll_ok=%d count=%u err=%s\n", ok ? 1 : 0, cnt, err.c_str());
            return ok ? 0 : 1;
        }
    }
    if (argv) LocalFree(argv);
    (void)lpCmdLine;

    // Self-elevate to Administrator so Vault, Task Scheduler & Registry actions always work seamlessly
    if (!IsAdminElevated()) {
        wchar_t exePath[MAX_PATH]{};
        GetModuleFileNameW(nullptr, exePath, MAX_PATH);
        SHELLEXECUTEINFOW sei{};
        sei.cbSize = sizeof(sei);
        sei.lpVerb = L"runas";
        sei.lpFile = exePath;
        sei.nShow  = SW_SHOWNORMAL;
        if (ShellExecuteExW(&sei)) {
            return 0;
        }
    }

    INITCOMMONCONTROLSEX icc{ sizeof(icc), ICC_STANDARD_CLASSES };
    InitCommonControlsEx(&icc);

    const wchar_t* clsName = L"FaceIdNativeManagerCpp20";
    WNDCLASSEXW wc{};
    wc.cbSize        = sizeof(wc);
    wc.lpfnWndProc   = MainWndProc;
    wc.hInstance     = hInst;
    wc.hCursor       = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon         = LoadIconW(nullptr, IDI_SHIELD);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
    wc.lpszClassName = clsName;
    RegisterClassExW(&wc);

    int w = 670, h = 672;
    int sx = (GetSystemMetrics(SM_CXSCREEN) - w) / 2;
    int sy = (GetSystemMetrics(SM_CYSCREEN) - h) / 2;

    HWND hwnd = CreateWindowExW(
        0, clsName,
        L"Face ID Control Center — 100% C++20 Native",
        WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
        sx, sy, w, h,
        nullptr, nullptr, hInst, nullptr);

    if (!hwnd) return 1;
    g_app.hwndMain = hwnd;

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return static_cast<int>(msg.wParam);
}
