// MBufo tray launcher (Windows): a small Sunshine-style system-tray icon
// that opens the web admin UI and can start/stop the `mbufo serve` process
// it spawned. The server is optional: with no `serve_args` in
// mbufo-tray.ini the tray only monitors an externally started server.
//
// mbufo-tray.ini (beside this exe), section [mbufo]:
//   port=8080                       health-check / Admin UI port
//   serve_args=llm -m C:\models\model.gguf -i 127.0.0.1 -p 8080
//                                   args after `mbufo serve` when spawning

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <winhttp.h>

#include <cstdio>
#include <string>

#pragma comment(lib, "winhttp.lib")
#pragma comment(lib, "shell32.lib")

namespace {

constexpr wchar_t kClassName[] = L"MBufoTrayWindow";
constexpr UINT kTrayCallback = WM_USER + 1;
constexpr UINT kOpenAdminCommand = WM_USER + 2;
constexpr int kTimerId = 1;
constexpr int kMenuAdmin = 1001;
constexpr int kMenuRestart = 1002;
constexpr int kMenuQuit = 1003;
constexpr int kMenuAutostart = 1004;
constexpr wchar_t kRunKey[] =
    L"Software\\Microsoft\\Windows\\CurrentVersion\\Run";
constexpr wchar_t kRunValue[] = L"MBufoTray";

HWND g_window = nullptr;
NOTIFYICONDATAW g_icon{sizeof(g_icon)};
HICON g_icon_handle = nullptr;
PROCESS_INFORMATION g_child{};
bool g_child_spawned = false;
int g_port = 8080;
std::wstring g_serve_args;
std::wstring g_exe_dir;
std::wstring g_self_path;
std::wstring g_mbufo_exe;
bool g_server_running = false;
bool g_first_run = false;

std::wstring ExePath() {
  wchar_t buffer[MAX_PATH]{};
  const DWORD length = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
  return std::wstring(buffer, length);
}

std::wstring ExeDir() {
  const std::wstring path = ExePath();
  const std::size_t slash = path.find_last_of(L"\\/");
  return slash == std::wstring::npos ? L"." : path.substr(0, slash);
}

// Start-with-Windows via the per-user Run key (no admin needed).
bool AutostartEnabled() {
  HKEY key = nullptr;
  if (RegOpenKeyExW(HKEY_CURRENT_USER, kRunKey, 0, KEY_QUERY_VALUE, &key) !=
      ERROR_SUCCESS)
    return false;
  wchar_t buffer[MAX_PATH]{};
  DWORD size = sizeof(buffer);
  const bool on = RegQueryValueExW(key, kRunValue, nullptr, nullptr,
                                   reinterpret_cast<LPBYTE>(buffer),
                                   &size) == ERROR_SUCCESS;
  RegCloseKey(key);
  return on;
}

void SetAutostart(bool enable) {
  HKEY key = nullptr;
  if (RegCreateKeyExW(HKEY_CURRENT_USER, kRunKey, 0, nullptr, 0, KEY_SET_VALUE,
                      nullptr, &key, nullptr) != ERROR_SUCCESS)
    return;
  if (enable) {
    const std::wstring value = L"\"" + g_self_path + L"\"";
    RegSetValueExW(key, kRunValue, 0, REG_SZ,
                   reinterpret_cast<const BYTE*>(value.c_str()),
                   static_cast<DWORD>((value.size() + 1) * sizeof(wchar_t)));
  } else {
    RegDeleteValueW(key, kRunValue);
  }
  RegCloseKey(key);
}

// First run: put a shortcut where Windows users actually look for apps —
// the desktop and the Start menu — so launching MBufo manually is a
// double-click, not hunting through the release folder.
void CreateShortcuts() {
  if (CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED) != S_OK &&
      CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED) != RPC_E_CHANGED_MODE)
    return;
  IShellLinkW* link = nullptr;
  if (SUCCEEDED(CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER,
                                 IID_IShellLinkW,
                                 reinterpret_cast<void**>(&link)))) {
    IPersistFile* file = nullptr;
    if (SUCCEEDED(link->QueryInterface(IID_IPersistFile,
                                       reinterpret_cast<void**>(&file)))) {
      link->SetPath(g_self_path.c_str());
      link->SetDescription(L"MBufo");
      link->SetIconLocation(g_self_path.c_str(), 0);
      const auto save_to = [&](int folder_id, const wchar_t* subdir) {
        wchar_t folder[MAX_PATH]{};
        if (FAILED(SHGetFolderPathW(nullptr, folder_id, nullptr, 0, folder)))
          return;
        std::wstring path = std::wstring(folder) + L"\\";
        if (subdir != nullptr && subdir[0] != L'\0') {
          CreateDirectoryW((path + subdir).c_str(), nullptr);
          path += std::wstring(subdir) + L"\\";
        }
        path += L"MBufo.lnk";
        if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES)
          file->Save(path.c_str(), TRUE);
      };
      save_to(CSIDL_DESKTOP, L"");
      save_to(CSIDL_PROGRAMS, L"MBufo");
      file->Release();
    }
    link->Release();
  }
  CoUninitialize();
}

void LoadSettings() {
  const std::wstring ini = g_exe_dir + L"\\mbufo-tray.ini";
  const bool ini_exists =
      GetFileAttributesW(ini.c_str()) != INVALID_FILE_ATTRIBUTES;
  g_first_run = !ini_exists;
  g_port = static_cast<int>(GetPrivateProfileIntW(
      L"mbufo", L"port", 8080, ini.c_str()));
  wchar_t args[1024]{};
  GetPrivateProfileStringW(L"mbufo", L"serve_args", L"", args,
                           static_cast<DWORD>(sizeof(args) / sizeof(args[0])),
                           ini.c_str());
  g_serve_args = args;
  if (!ini_exists) {
    // First run (double-click from the release zip): start the Admin UI in
    // multi-model mode with no primary model; models are loaded/downloaded
    // from the Admin UI catalog. An ini with empty serve_args instead
    // means monitor-only (server started by the user).
    g_serve_args = L"llm --multi-model -i 127.0.0.1 -p " +
                   std::to_wstring(g_port);
  }
  g_mbufo_exe = g_exe_dir + L"\\mbufo.exe";
}

std::wstring AdminUrl() {
  return L"http://127.0.0.1:" + std::to_wstring(g_port) + L"/admin";
}

void OpenAdminUi() {
  ShellExecuteW(nullptr, L"open", AdminUrl().c_str(), nullptr, nullptr,
                SW_SHOWNORMAL);
}

bool ServerResponds() {
  bool running = false;
  HINTERNET session = WinHttpOpen(L"MBufoTray/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY,
                                  WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS,
                                  0);
  if (session != nullptr) {
    WinHttpSetTimeouts(session, 800, 800, 800, 800);
    HINTERNET connection =
        WinHttpConnect(session, L"127.0.0.1",
                       static_cast<INTERNET_PORT>(g_port), 0);
    if (connection != nullptr) {
      HINTERNET request = WinHttpOpenRequest(
          connection, L"GET", L"/v1/models", nullptr, WINHTTP_NO_REFERER,
          WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
      if (request != nullptr) {
        if (WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                               WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
            WinHttpReceiveResponse(request, nullptr)) {
          DWORD status = 0;
          DWORD size = sizeof(status);
          if (WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE |
                                               WINHTTP_QUERY_FLAG_NUMBER,
                                  WINHTTP_HEADER_NAME_BY_INDEX, &status, &size,
                                  WINHTTP_NO_HEADER_INDEX)) {
            running = status == 200;
          }
        }
        WinHttpCloseHandle(request);
      }
      WinHttpCloseHandle(connection);
    }
    WinHttpCloseHandle(session);
  }
  return running;
}

void UpdateTrayTip() {
  const wchar_t* state = g_server_running ? L"running" : L"not running";
  swprintf_s(g_icon.szTip, L"MBufo (%s, port %d)", state, g_port);
  Shell_NotifyIconW(NIM_MODIFY, &g_icon);
}

void LogLine(const wchar_t* what) {
  FILE* file = nullptr;
  const std::wstring path = g_exe_dir + L"\\mbufo-tray.log";
  if (_wfopen_s(&file, path.c_str(), L"a") == 0 && file != nullptr) {
    // Log text is ASCII by construction (paths included); write narrow.
    std::string narrow;
    for (const wchar_t* p = what; *p != L'\0'; ++p)
      narrow.push_back(*p < 0x80 ? static_cast<char>(*p) : '?');
    fprintf(file, "%s\n", narrow.c_str());
    fclose(file);
  }
}

bool SpawnServer() {
  if (g_child_spawned)
    return true;
  if (g_serve_args.empty()) {
    LogLine(L"spawn skipped: serve_args empty (see mbufo-tray.ini)");
    return false;
  }
  std::wstring command = L"\"" + g_mbufo_exe + L"\" serve " + g_serve_args;
  {
    std::wstring entry = L"spawning: " + command;
    LogLine(entry.c_str());
  }
  // The tray is a GUI-subsystem process (no stdio handles of its own);
  // passing those NULL handles through USESTDHANDLES makes the child
  // exit at startup. Redirect the child's output to a log file instead.
  SECURITY_ATTRIBUTES inherit_sa{sizeof(inherit_sa), nullptr, TRUE};
  HANDLE server_log = CreateFileW(
      (g_exe_dir + L"\\mbufo-server.log").c_str(), GENERIC_WRITE,
      FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit_sa, OPEN_ALWAYS,
      FILE_ATTRIBUTE_NORMAL, nullptr);
  if (server_log == INVALID_HANDLE_VALUE)
    server_log = nullptr;
  STARTUPINFOW startup{sizeof(startup)};
  startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
  startup.wShowWindow = SW_HIDE;
  startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
  startup.hStdOutput = server_log;
  startup.hStdError = server_log;
  const BOOL spawned = CreateProcessW(g_mbufo_exe.c_str(), command.data(),
                                      nullptr, nullptr, TRUE, 0, nullptr,
                                      g_exe_dir.c_str(), &startup, &g_child);
  if (server_log != nullptr)
    CloseHandle(server_log);
  if (!spawned) {
    wchar_t buffer[128]{};
    swprintf_s(buffer, L"spawn failed: CreateProcess error=%lu cmd=%s",
               GetLastError(), command.c_str());
    LogLine(buffer);
    return false;
  }
  wchar_t buffer[128]{};
  swprintf_s(buffer, L"spawned mbufo.exe pid=%lu", g_child.dwProcessId);
  LogLine(buffer);
  g_child_spawned = true;
  return true;
}

void StopSpawnedServer() {
  if (!g_child_spawned)
    return;
  DWORD exit_code = 0;
  if (GetExitCodeProcess(g_child.hProcess, &exit_code) &&
      exit_code == STILL_ACTIVE) {
    TerminateProcess(g_child.hProcess, 0);
    WaitForSingleObject(g_child.hProcess, 3000);
  }
  CloseHandle(g_child.hThread);
  CloseHandle(g_child.hProcess);
  g_child = {};
  g_child_spawned = false;
}

void ShowContextMenu() {
  POINT cursor{};
  GetCursorPos(&cursor);
  HMENU menu = CreatePopupMenu();
  AppendMenuW(menu, MF_STRING, kMenuAdmin, L"Open Admin UI");
  AppendMenuW(menu, MF_STRING | (g_child_spawned ? MF_ENABLED : MF_DISABLED),
              kMenuRestart, L"Restart Server");
  AppendMenuW(menu, MF_STRING |
                        (AutostartEnabled() ? MF_CHECKED : MF_UNCHECKED),
              kMenuAutostart, L"Start with Windows");
  AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
  AppendMenuW(menu, MF_STRING, kMenuQuit,
              g_child_spawned ? L"Quit MBufo" : L"Quit Tray Icon");
  SetForegroundWindow(g_window);
  TrackPopupMenu(menu, TPM_BOTTOMALIGN | TPM_LEFTALIGN, cursor.x, cursor.y, 0,
                 g_window, nullptr);
  DestroyMenu(menu);
}

LRESULT CALLBACK WindowProcedure(HWND window, UINT message, WPARAM wparam,
                                 LPARAM lparam) {
  switch (message) {
    case WM_TIMER:
      g_server_running = ServerResponds();
      UpdateTrayTip();
      return 0;
    case kTrayCallback:
      if (LOWORD(lparam) == WM_LBUTTONUP ||
          LOWORD(lparam) == WM_LBUTTONDBLCLK) {
        OpenAdminUi();
      } else if (LOWORD(lparam) == WM_RBUTTONUP) {
        ShowContextMenu();
      }
      return 0;
    case kOpenAdminCommand:  // second instance asked us to open the UI
      OpenAdminUi();
      return 0;
    case WM_COMMAND:
      switch (LOWORD(wparam)) {
        case kMenuAdmin:
          OpenAdminUi();
          return 0;
        case kMenuRestart:
          StopSpawnedServer();
          SpawnServer();
          return 0;
        case kMenuAutostart:
          SetAutostart(!AutostartEnabled());
          return 0;
        case kMenuQuit:
          DestroyWindow(window);
          return 0;
      }
      break;
    case WM_DESTROY:
      StopSpawnedServer();
      Shell_NotifyIconW(NIM_DELETE, &g_icon);
      if (g_icon_handle != nullptr)
        DestroyIcon(g_icon_handle);
      PostQuitMessage(0);
      return 0;
    case WM_ENDSESSION:
      StopSpawnedServer();
      break;
    default:
      break;
  }
  return DefWindowProcW(window, message, wparam, lparam);
}

}  // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, wchar_t*, int) {
  // Single instance: a second launch just opens the Admin UI.
  if (HWND existing = FindWindowW(kClassName, nullptr)) {
    PostMessageW(existing, kOpenAdminCommand, 0, 0);
    return 0;
  }

  g_self_path = ExePath();
  g_exe_dir = ExeDir();
  LoadSettings();

  WNDCLASSW window_class{sizeof(window_class)};
  window_class.lpfnWndProc = WindowProcedure;
  window_class.hInstance = instance;
  window_class.lpszClassName = kClassName;
  if (RegisterClassW(&window_class) == 0)
    return 1;
  g_window = CreateWindowExW(0, kClassName, L"MBufo Tray", 0, 0, 0, 0, 0,
                             HWND_MESSAGE, nullptr, instance, nullptr);
  if (g_window == nullptr)
    return 1;

  g_icon_handle = LoadIconW(instance, MAKEINTRESOURCEW(101));
  if (g_icon_handle == nullptr)
    g_icon_handle = ExtractIconW(instance, g_mbufo_exe.c_str(), 0);
  if (g_icon_handle == nullptr)
    g_icon_handle = LoadIconW(nullptr, MAKEINTRESOURCEW(32512));  // IDI_APPLICATION
  g_icon.hWnd = g_window;
  g_icon.uID = 1;
  g_icon.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
  g_icon.uCallbackMessage = kTrayCallback;
  g_icon.hIcon = g_icon_handle;
  swprintf_s(g_icon.szTip, L"MBufo (port %d)", g_port);
  if (Shell_NotifyIconW(NIM_ADD, &g_icon) == FALSE)
    return 1;
  g_icon.uVersion = NOTIFYICON_VERSION_4;
  Shell_NotifyIconW(NIM_SETVERSION, &g_icon);

  if (g_first_run)
    CreateShortcuts();
  if (!g_serve_args.empty())
    SpawnServer();
  g_server_running = ServerResponds();
  UpdateTrayTip();
  SetTimer(g_window, kTimerId, 2000, nullptr);

  MSG message{};
  while (GetMessageW(&message, nullptr, 0, 0) > 0) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  return 0;
}
