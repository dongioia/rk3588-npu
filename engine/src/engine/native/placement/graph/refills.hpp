// SPDX-License-Identifier: AGPL-3.0-only
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <array>
struct Counter {
    int fd;
    struct Sample { uint64_t count,enabled,running; };
    Sample start{};
    Counter(const char *event,int id){
        const std::string root="/sys/bus/event_source/devices/armv8_cortex_a76/";
        int type;
        std::string spec;
        check(bool(std::ifstream(root+"type")>>type),"PMU type");
        check(bool(std::ifstream(root+"events/"+event)>>spec) &&
              spec.find("event=")==0 && std::stoi(spec.substr(6),nullptr,0)==id,"PMU event");
        perf_event_attr a{};
        a.size=sizeof(a);a.type=type;a.config=id;
        a.inherit=1;a.exclude_kernel=1;a.exclude_hv=1;
        a.read_format=PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
        fd=syscall(SYS_perf_event_open,&a,0,-1,-1,PERF_FLAG_FD_CLOEXEC);
        check(fd>=0,"PMU open");
    }
    Sample sample(){
        Sample x;
        check(read(fd,&x,sizeof(x))==sizeof(x),"read PMU");
        return x;
    }
    uint64_t finish(){
        auto x=sample();
        auto enabled=x.enabled-start.enabled,running=x.running-start.running;
        check(enabled && running==enabled && x.count>start.count,"PMU scheduling");
        return x.count-start.count;
    }
    ~Counter(){close(fd);}
};
