// SPDX-License-Identifier: GPL-2.0
/*
 * App launch boost (4.14.357 / MTK uclamp port).
 *
 * Adapted from Rakkashin Kernel (kernel/launch_boost.c, 6.12 GKI) to the
 * older MTK uclamp API in this tree.  The upstream version drives uclamp
 * through sched_setattr_nocheck() + SCHED_FLAG_UTIL_CLAMP_MIN, which does
 * not exist on 4.14.  Here we use MediaTek's exported set_task_util_min()
 * (kernel/sched/core.c), the same API fpsgo and wlan use to boost tasks.
 *
 * When zygote specializes a fork into an app (setresuid from root to an app
 * UID), give that first thread a uclamp.min floor so the cold start runs on
 * fast cores at high frequency from the first instruction, before the
 * framework's own hints arrive.
 *
 * The window is adaptive: after min_ms the thread's PELT utilization is
 * polled every POLL_MS, and the boost ends once it stays below settle_util
 * for two polls in a row (launch work done), or at max_ms at the latest.
 * Heavy apps keep it for as long as they need, light apps give it back early.
 *
 * The boost is not inherited by children: MTK uclamp_fork() resets a child's
 * clamp to uclamp_none(), so RenderThread / binder threads started during
 * launch begin unclamped.  When the window ends the original clamp is
 * restored, unless something else changed the clamp meanwhile.
 *
 * Tunables (module params):
 *   /sys/module/launch_boost/parameters/enabled     (default Y)
 *   /sys/module/launch_boost/parameters/min_ms      (default 300)
 *   /sys/module/launch_boost/parameters/max_ms      (default 2000)
 *   /sys/module/launch_boost/parameters/settle_util (0..1024, default 150)
 *   /sys/module/launch_boost/parameters/uclamp_min  (0..1024, default 1024)
 */

#include <linux/kernel.h>
#include <linux/module.h>
#include <linux/init.h>
#include <linux/types.h>
#include <linux/sched.h>
#include <linux/sched/task.h>
#include <linux/workqueue.h>
#include <linux/errno.h>
#include <linux/jiffies.h>
#include <linux/mutex.h>
#include <linux/rcupdate.h>
#include <linux/slab.h>

/* MediaTek exported uclamp helpers (kernel/sched/core.c), no global header. */
extern int set_task_util_min(pid_t pid, unsigned int util_min);

#undef MODULE_PARAM_PREFIX
#define MODULE_PARAM_PREFIX "launch_boost."

#define AID_APP_START  10000   /* first app UID */
#define AID_APP_END    19999   /* last app UID; above are sandboxes/isolated */
#define AID_USER_OFFSET 100000 /* per-user UID range */

static bool enabled = true;
module_param(enabled, bool, 0644);

#define POLL_MS 100
static unsigned int min_ms = 300;
module_param(min_ms, uint, 0644);
static unsigned int max_ms = 2000;
module_param(max_ms, uint, 0644);
static unsigned int settle_util = 150;
module_param(settle_util, uint, 0644);
static unsigned int uclamp_min = SCHED_CAPACITY_SCALE;
module_param(uclamp_min, uint, 0644);

/* Lock protecting the clamp + the delayed-work bookkeeping against a
 * concurrent setresuid from another thread of the same app. */
static DEFINE_MUTEX(lb_lock);

struct launch_boost {
	struct delayed_work work;
	struct task_struct *p;
	pid_t pid;
	unsigned int boost;
	unsigned int orig_min;
	bool orig_user_defined;
	unsigned long start;   /* jiffies */
	unsigned int quiet;    /* consecutive polls below settle_util */
};

/* Restore the clamp this boost installed, but only if it is still ours. */
static void restore_clamp(struct launch_boost *lb)
{
	struct task_struct *p = lb->p;

	if (p->uclamp[UCLAMP_MIN].user_defined &&
	    p->uclamp[UCLAMP_MIN].value == lb->boost)
		set_task_util_min(lb->pid, lb->orig_min);
}

static void launch_boost_poll(struct work_struct *work)
{
	struct launch_boost *lb =
		container_of(to_delayed_work(work), struct launch_boost, work);
	struct task_struct *p = lb->p;
	unsigned long age;

	mutex_lock(&lb_lock);

	age = jiffies - lb->start;
	/* uclamp_se is a plain struct here; a racy read only risks a late
	 * decision.  task is pinned by get_task_struct() for the window. */
	if (!(p->flags & PF_EXITING) && age < msecs_to_jiffies(max_ms)) {
		if (age < msecs_to_jiffies(min_ms) ||
		    p->se.avg.util_avg >= settle_util)
			lb->quiet = 0;
		else
			lb->quiet++;

		if (lb->quiet < 2) {
			queue_delayed_work(system_unbound_wq, &lb->work,
					   msecs_to_jiffies(POLL_MS));
			mutex_unlock(&lb_lock);
			return;
		}
	}

	if (!(p->flags & PF_EXITING))
		restore_clamp(lb);

	put_task_struct(p);
	kfree(lb);
	mutex_unlock(&lb_lock);
}

static bool is_app_uid(uid_t uid)
{
	uid_t appid = uid % AID_USER_OFFSET;

	return appid >= AID_APP_START && appid <= AID_APP_END;
}

/* Called from sys_setresuid() with the OLD cred still in place. */
void launch_boost_setuid(uid_t old_uid, uid_t new_uid)
{
	struct task_struct *p = current;
	struct launch_boost *lb;
	unsigned int boost;

	if (!READ_ONCE(enabled) || old_uid != 0 || !is_app_uid(new_uid) ||
	    !p->mm || (p->flags & PF_KTHREAD))
		return;

	boost = min_t(unsigned int, READ_ONCE(uclamp_min), SCHED_CAPACITY_SCALE);
	if (!boost)
		return;

	mutex_lock(&lb_lock);

	/* Already at or above the floor, e.g. set by the framework. */
	if (p->uclamp[UCLAMP_MIN].user_defined &&
	    p->uclamp[UCLAMP_MIN].value >= boost) {
		mutex_unlock(&lb_lock);
		return;
	}

	lb = kmalloc(sizeof(*lb), GFP_KERNEL);
	if (!lb) {
		mutex_unlock(&lb_lock);
		return;
	}

	lb->p = p;
	lb->pid = task_pid_nr(p);
	lb->boost = boost;
	lb->orig_min = p->uclamp[UCLAMP_MIN].value;
	lb->orig_user_defined = p->uclamp[UCLAMP_MIN].user_defined;
	lb->start = jiffies;
	lb->quiet = 0;

	if (set_task_util_min(lb->pid, boost)) {
		kfree(lb);
		mutex_unlock(&lb_lock);
		return;
	}

	get_task_struct(p);
	INIT_DELAYED_WORK(&lb->work, launch_boost_poll);
	queue_delayed_work(system_unbound_wq, &lb->work,
			   msecs_to_jiffies(POLL_MS));
	mutex_unlock(&lb_lock);
}
EXPORT_SYMBOL_GPL(launch_boost_setuid);

static int __init launch_boost_init(void)
{
	pr_info("launch_boost: app cold-start boost enabled (min=%ums max=%ums util=%u)\n",
		min_ms, max_ms, settle_util);
	return 0;
}
late_initcall(launch_boost_init);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Rakkashin (original), 4.14.357 port");
MODULE_DESCRIPTION("Adaptive per-app uclamp boost on cold start");
