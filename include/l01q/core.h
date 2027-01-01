#pragma once
// Slim L01Q core header: consteval compiler, IR, magic-div, branchless helpers, and hw probe.
// Include optional domain headers (<l01q/batch.h>, <l01q/ring.h>, <l01q/debug.h>, <l01q/runtime.h>,
// <l01q/map.h>, <l01q/cal.h>, <l01q/lut2d.h>, <l01q/lockfree.h>, <l01q/quant.h>, <l01q/thread.h>)
// individually as needed, or include <l01q/l01q.h> for the full batteries-included umbrella.
//
// Compile-time feature opt-outs (define before including <l01q/core.h> or <l01q/l01q.h>):
//   -DL01Q_NO_ANIM    : omit animation/quaternion/dual-quaternion/camera built-ins
//   -DL01Q_NO_LINALG  : omit vec2..4 & mat2..4 built-ins (implies L01Q_NO_ANIM) and shrink Compiler stack
//   -DL01Q_MINIMAL    : shorthand for L01Q_NO_LINALG + L01Q_NO_ANIM

#include <l01q/branchless.h>
#include <l01q/compiler.h>
#include <l01q/fixed_string.h>
#include <l01q/hw.h>
#include <l01q/ir.h>
#include <l01q/magic_div.h>
