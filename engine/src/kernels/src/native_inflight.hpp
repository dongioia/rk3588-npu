// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

namespace sequence {
class NativeInFlight {
public:
    explicit NativeInFlight(void (*stop)()) noexcept : stop_(stop) {}
    NativeInFlight(const NativeInFlight&) = delete;
    NativeInFlight& operator=(const NativeInFlight&) = delete;
    void attempt() noexcept { uncertain_=true; }
    void retired() noexcept { uncertain_=false; }
    ~NativeInFlight() noexcept { if(uncertain_)stop_(); }
private:
    void (*stop_)();
    bool uncertain_=false;
};
}
