// SPDX-License-Identifier: GPL-2.0-only
// force-timeout JOBS: submit jobs that never finish, to exercise Rocket's timeout, register dump and reset.
// Run it with no other NPU user. Build: gcc -O2 -Wall -D__user= -I LINUX/include/uapi/drm force-timeout.c -o force-timeout
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include "rocket_accel.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int fd;
static void call(unsigned long request, void *argument, const char *what)
{
	if (ioctl(fd, request, argument)) { fprintf(stderr, "%s: %s\n", what, strerror(errno)); exit(1); }
}

int main(int argc, char **argv)
{
	int jobs = argc > 1 ? atoi(argv[1]) : 1;
	fd = open("/dev/accel/accel0", O_RDWR);
	if (fd < 0) { perror("/dev/accel/accel0"); return 1; }
	for (int i = 0; i < jobs; i++) {
		struct drm_rocket_create_bo in = { .size = 4096 }, out = { .size = 4096 };
		call(DRM_IOCTL_ROCKET_CREATE_BO, &in, "create");
		call(DRM_IOCTL_ROCKET_CREATE_BO, &out, "create");
		void *commands = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, in.offset);
		if (commands == MAP_FAILED) { perror("mmap"); return 1; }
		memset(commands, 0, 4096);  // no command enables a unit, so no completion interrupt comes
		struct drm_rocket_fini_bo fini = { .handle = in.handle };
		call(DRM_IOCTL_ROCKET_FINI_BO, &fini, "fini");
		struct drm_rocket_task task = { .regcmd = in.dma_address, .regcmd_count = 16 };
		struct drm_rocket_job job = { .tasks = (uintptr_t)&task, .in_bo_handles = (uintptr_t)&in.handle,
			.out_bo_handles = (uintptr_t)&out.handle, .task_count = 1, .task_struct_size = sizeof(task),
			.in_bo_handle_count = 1, .out_bo_handle_count = 1 };
		struct drm_rocket_submit submit = { .jobs = (uintptr_t)&job, .job_count = 1, .job_struct_size = sizeof(job) };
		struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
		struct drm_rocket_prep_bo wait = { .handle = out.handle, .timeout_ns = (t.tv_sec + 10) * 1000000000LL };
		double start = now();
		call(DRM_IOCTL_ROCKET_SUBMIT, &submit, "submit");
		int failed = ioctl(fd, DRM_IOCTL_ROCKET_PREP_BO, &wait) ? errno : 0;
		printf("job %d: wait %s after %.0f ms\n", i, failed ? strerror(failed) : "returned", (now() - start) * 1e3);
	}
	return 0;
}
