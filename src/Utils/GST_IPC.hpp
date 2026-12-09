/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief GRUSOFT TEMPLATE	- IPC,pipe,shm
 *  \author Yingshi Chen
 */
#pragma once
#include <unistd.h>
#include <future>
#include <thread>

#include "../g_def_x.hpp"
#include "GST_obj.hpp"

class Engine_PIPE {
   public:
    // args: the model options; "--serve" is added here. Returns once the engine says READY.
    explicit Engine_PIPE(int flag = 0x0);

    virtual bool Start(std::vector<std::string> args, int flag = 0x0) { return true; }
    ~Engine_PIPE() { shutdown(); }
    Engine_PIPE(const Engine_PIPE&) = delete;

    int app_fd() const { return saved_out_; }  // print here while the engine runs, not to stdout

    void stop() { send("STOP"); }  // safe from another thread or from on_token

   protected:
    void send(std::string s) {
        s += '\n';
        std::lock_guard<std::mutex> lock(write_mutex_);
        for (size_t done = 0; done < s.size();) {
            const ssize_t n = write(to_engine_, s.data() + done, s.size() - done);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0)
                throw std::runtime_error("cannot write to the engine");
            done += (size_t)n;
        }
    }
    bool read_line(std::string& line) {
        line.clear();
        for (int c; (c = std::fgetc(from_engine_)) != EOF;) {
            if (c == '\n')
                return true;
            line += (char)c;
        }
        return false;
    }
    void shutdown();

    virtual bool isRun() {        
        return isStart_;
    }

    std::vector<std::string> args_;
    int saved_in_ = -1, saved_out_ = -1, to_engine_ = -1;
    FILE* from_engine_ = nullptr;
    bool isStart_      = false;
    std::thread engine_thread_;
    std::promise<void> engine_done_promise_;
    std::future<void> engine_done_future_ = engine_done_promise_.get_future();
    std::mutex write_mutex_;
};