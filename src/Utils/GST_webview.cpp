#include <curl/curl.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include "../../assets/ui_html.h"
#include "GST_Application.hpp"
#include "json/json12.hpp"

namespace {

// Length of a UTF-8 sequence from its first byte; 0 if it cannot start one.
size_t utf8_len(unsigned char c) { return c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0; }

// Replace invalid UTF-8 with U+FFFD, so JavaScript always receives valid text.
std::string clean_utf8(const std::string& in) {
    std::string out;
    for (size_t i = 0; i < in.size();) {
        const size_t len = utf8_len(in[i]);
        bool ok          = len > 0 && i + len <= in.size();
        for (size_t k = 1; ok && k < len; ++k) ok = (static_cast<unsigned char>(in[i + k]) & 0xC0) == 0x80;
        if (ok && len > 2) {  // overlong forms, surrogates, out of range
            const unsigned char c = in[i], d = in[i + 1];
            ok = !(c == 0xE0 && d < 0xA0) && !(c == 0xED && d > 0x9F) && !(c == 0xF0 && d < 0x90) && !(c == 0xF4 && d > 0x8F);
        }
        if (ok) {
            out.append(in, i, len);
            i += len;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

// A token may end inside a character: return the complete part, keep the rest.
std::string take_complete(std::string& pending) {
    size_t cut = pending.size();
    for (size_t back = 1; back <= 3 && back <= pending.size(); ++back) {
        const unsigned char c = pending[pending.size() - back];
        if ((c & 0xC0) == 0x80)
            continue;  // continuation byte
        if (utf8_len(c) > back)
            cut = pending.size() - back;
        break;
    }
    std::string ready = pending.substr(0, cut);
    pending.erase(0, cut);
    return ready;
}

std::string js_string(const std::string& s) { return JSON(clean_utf8(s)).dump(); }

// First argument of a JavaScript call (arguments arrive as a JSON array).
JSON first_arg(const std::string& req) {
    std::string err;
    const JSON args = JSON::parse(req, err);
    if (!err.empty() || !args.is_array() || args.array_items().empty())
        throw std::runtime_error("bad arguments: " + err);
    return args.array_items()[0];
}

std::string result_json(bool ok, bool aborted, const std::string& error) {
    JSON j{JSON::object{}};
    j["ok"]      = ok;
    j["aborted"] = aborted;
    if (!error.empty())
        j["error"] = clean_utf8(error);
    return j.dump();
}

std::string save_chat(const std::string& text) {
    namespace fs       = std::filesystem;
    const char* home   = std::getenv("HOME");
    const fs::path dir = fs::path(home ? home : ".") / "Downloads";
    fs::create_directories(dir);
    fs::path file;
    int i = 1;
    do {
        file = dir / ("strata-chat-" + std::to_string(i++) + ".md");
    } while (fs::exists(file));
    std::ofstream out(file);
    out << text;
    out.close();
    if (!out)
        throw std::runtime_error("could not write " + file.string());
    return file.string();
}

}  // namespace

int GST_MVC_APP::Swim() {
    closing_ = false;
#ifdef _USE_WEBVIEW_
    view_    = std::make_unique<webview::webview>(false, nullptr);
    view_->set_title("Strata");
    view_->set_size(1100, 820, WEBVIEW_HINT_NONE);
    Bind();
    view_->set_html(UI_HTML);

    // Ctrl+C and SIGTERM clear the running flag; check it from the GTK loop.
    const guint timer = g_timeout_add(
        100,
        [](gpointer p) -> gboolean {
            auto* app = static_cast<GST_MVC_APP*>(p);
            if (app->iRunning() <= 0)
                app->view_->terminate();
            return G_SOURCE_CONTINUE;
        },
        this);

    view_->run();  // returns when the window closes or terminate() is called

    g_source_remove(timer);
    closing_ = true;
    stop_    = true;
    if (worker_.joinable())
        worker_.join();
    view_.reset();
#endif
    return KOIFISH_OK;
}

// Queue JavaScript to run on the UI thread. Safe to call from the worker.
void GST_MVC_APP::Post(const std::string& js) {
    if (closing_)
        return;
#ifdef _USE_WEBVIEW_
    view_->dispatch([this, js] {
        if (!closing_)
            view_->eval(js);
    });
#endif
}

// One job at a time. The job's result resolves the JavaScript promise.
void GST_MVC_APP::StartJob(const std::string& id, std::function<void()> job) {
#ifdef _USE_WEBVIEW_
    if (busy_) {
        view_->resolve(id, 0, result_json(false, false, "Engine is busy"));
        return;
    }
    if (worker_.joinable())
        worker_.join();
    busy_   = true;
    stop_   = false;
    worker_ = std::thread([this, id, job] {
        std::string result;
        try {
            job();
            result = result_json(true, stop_, "");
        } catch (const std::exception& e) {
            result = result_json(false, stop_, e.what());
        } catch (...) {
            result = result_json(false, stop_, "unknown error");
        }
        if (closing_)
            return;
        // Queued after all tokens, so the page receives them first.
        view_->dispatch([this, id, result] {
            if (closing_)
                return;
            busy_ = false;
            view_->resolve(id, 0, result);
        });
    });
#endif
}

void GST_MVC_APP::Bind() {
#ifdef _USE_WEBVIEW_
    view_->bind(
        "chat",
        [this](const std::string& id, const std::string& req, void*) {
            StartJob(id, [this, req] {
                std::string think, text;  // incomplete UTF-8 bytes
                auto send = [this](const std::string& r, const std::string& c) {
                    if (!r.empty() || !c.empty())
                        Post("window.onToken(" + js_string(r) + "," + js_string(c) + ")");
                };
                const TokenSink emit = [&](const std::string& r, const std::string& c) {
                    think += r;
                    text += c;
                    const std::string ready_r = take_complete(think);
                    send(ready_r, take_complete(text));
                };
                OnGenerate(first_arg(req), emit, stop_);
                send(think, text);  // flush any leftover bytes
            });
        },
        nullptr);

    view_->bind(
        "setLoaded", [this](const std::string& id, const std::string& req, void*) { StartJob(id, [this, req] { OnSetLoaded(first_arg(req).bool_value()); }); },
        nullptr);

    view_->bind("stopChat", [this](const std::string&) -> std::string {
        stop_ = true;
        return "null";
    });
    view_->bind("appStatus", [this](const std::string&) -> std::string {
        JSON j{JSON::object{}};
        j["loaded"] = IsLoaded();
        j["busy"]   = busy_.load();
        return j.dump();
    });
    view_->bind("getMetrics", [this](const std::string&) -> std::string { return OnMetrics().dump(); });
    view_->bind("getProps", [this](const std::string&) -> std::string { return OnProps().dump(); });
    view_->bind("saveChat", [](const std::string& req) -> std::string {
        try {
            return js_string(save_chat(first_arg(req).string_value()));
        } catch (const std::exception& e) {
            return js_string(std::string("Save failed: ") + e.what());
        }
    });
#endif
}
