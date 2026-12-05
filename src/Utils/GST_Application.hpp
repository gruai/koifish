/**
 *  SPDX-FileCopyrightText: 2019-2026 Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief GRUSOFT TEMPLATE	- Application
 *  \author Yingshi Chen
 */

#pragma once

#include <unistd.h>

#include <csignal>
#include <iostream>
#include <thread>

#include "../CLI_params.hpp"
#include "../g_def_x.hpp"
#include "GST_obj.hpp"
#ifdef _USE_WEBVIEW_
#include "webview/webview.h"
#endif

struct AppMetaInfo {
    std::string name;
    std::string version;
    std::filesystem::path exe;

    std::filesystem::path dir() const { return exe.parent_path(); }
};
struct AppResult {
    std::error_code error_code;
    std::string error_message;

    AppResult() {}

    AppResult(const std::error_code& code, const std::string& message = "") : error_code(code), error_message(message) {}

    bool success() const { return !error_code; }
    bool failed() const { return static_cast<bool>(error_code); }

    explicit operator bool() const { return success(); }
};

void KOIFISH_Device_Info(int flag);

class GST_Application {
   private:
    static bool g_running;
    static GST_Application* g_instance;

    std::chrono::system_clock::time_point start_time_, end_time_;

   protected:
    AppMetaInfo meta_;  // name_ = "GST_Application",
    string fish_name_ = "fish";
    CmdLineParser cli_parser_;
    virtual bool ParseCmdline(int flag = 0x0) { return true; }
    CLI_params params_;

   public:
    GST_Application(const string& _name, int argc, char* argv[], int flag = 0x0);

    virtual ~GST_Application();

    /**
     * keep running if return >0, otherwise exit right now!
     *
     *
     *
     * */
    virtual int iRunning() {
        //[todo]
        if (g_running)
            return 1;
        // _INFO("[APP] status=%d\n", (int)g_running);
        return -1;
    }

    // Similar to OnInitInstance
    virtual bool Initialize();

    static GST_Application* GetInstance() {
        if (!g_instance) {
            throw SafeExit("GST_Application instance not initialized");
        }
        return g_instance;
    }
    std::string getMetaInfo(int type, int flag = 0x0);
    // Similar to OnExitInstance
    virtual void Cleanup();

    // Main loop
    virtual int Swim() {
        while (iRunning()) {
            // Process events, handle signals, etc.
            ProcessEvents();
            usleep(100000);  // 100ms sleep
        }
        return KOIFISH_OK;
    }

    virtual int Run();

   private:
    void SetupSignalHandlers() {
        signal(SIGINT, SignalHandler);   // Ctrl+C
        signal(SIGTERM, SignalHandler);  // Termination signal
        signal(SIGHUP, SignalHandler);   // Hangup (reload config)
    }

    static void SignalHandler(int signal) {
        // std::cout << "\nReceived signal: " << signal << std::endl;
        switch (signal) {
            case SIGINT:
                _WARN("\n[APP] Ternimated by user(Ctrl+C)! signal=%d running=%d\n", signal, (int)g_running);
                g_running = false;
                break;
            case SIGTERM:
                _WARN("\n[APP] Ternimated by user! signal=%d running=%d\n", signal, (int)g_running);
                g_running = false;
                break;
            case SIGHUP:
                _INFO("[APP] Received signal=%d running=%d\n", signal, (int)g_running);
                if (g_instance) {
                    g_instance->ReloadConfiguration();
                }
                break;
        }
    }

    bool InitializeLogging() {
        std::cout << "Initializing system logging..." << std::endl;
        // syslog, file logging, etc.
        return true;
    }

    void CleanupLogging() { std::cout << "Cleaning up logging...OK" << std::endl; }

    void ProcessEvents() {
        // Demo just output ....
        static int counter = 0;
        if (counter++ % 10 == 0) {
            std::cout << "." << std::flush;
        }
    }

    void ReloadConfiguration() { std::cout << "Reloading configuration..." << std::endl; }
};
// extern std::string g_sAppName, g_sAppPath;

class GST_MVC_APP : public GST_Application {
   public:
    // Send newly generated text to the page; either part may be empty.
    using TokenSink = std::function<void(const std::string& reasoning, const std::string& content)>;

    GST_MVC_APP(const std::string& name, int argc, char* argv[], int flag = 0x0) : GST_Application(name, argc, argv, flag) {}

    int Swim() override;

   protected:
    // Runs on a worker thread. request: {messages:[{role,content}], temperature?, ...}
    // Check `stop` between tokens and return when it is true. Throw to report errors.
    virtual void OnGenerate(const json11::Json& request, const TokenSink& emit, const std::atomic<bool>& stop) = 0;
    // Runs on a worker thread. Throw to report errors.
    virtual void OnSetLoaded(bool load) = 0;

    // These run on the UI thread, possibly while a worker is busy:
    // keep them quick and thread-safe.
    virtual bool IsLoaded() const = 0;
    virtual json11::Json OnMetrics() { return json11::Json{json11::Json::object{}}; }
    virtual json11::Json OnProps() { return json11::Json{json11::Json::object{}}; }

   private:
    void Bind();
    void StartJob(const std::string& id, std::function<void()> job);
    void Post(const std::string& js);
#ifdef _USE_WEBVIEW_
    std::unique_ptr<webview::webview> view_;
#endif
    std::thread worker_;
    std::atomic<bool> busy_{false}, stop_{false}, closing_{false};
};