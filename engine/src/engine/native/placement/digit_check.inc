// SPDX-License-Identifier: AGPL-3.0-only
// CPU reference for the four doublings and the final low-digit add.
static void digit_reference(const int32_t *src,int32_t *dst){
    for(int b=0;b<9;b++)for(int j=0;j<112*768;j++){
        int pos=2*b*112*768+j;
        int64_t hi=src[pos+112*768];
        for(int i=0;i<4;i++){
            hi+=hi;
            require(hi>=INT32_MIN && hi<=INT32_MAX,"EW range");
        }
        hi+=src[pos];
        require(hi>=INT32_MIN && hi<=INT32_MAX,"digit range");
        dst[(7*b+6)*112*768+j]=int32_t(hi);
    }
}
static double cpu_ms(){
    timespec t{};
    require(!clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t),"CPU clock");
    return t.tv_sec*1000.+t.tv_nsec*1e-6;
}
