# Buffers: rules for agents

1. Allocate buffers once, at New or Configure. Nothing allocates after start-up.
   Source: owner `decisions.md` 2026-12-10 "static buffers" (no heap allocation after start-up); `x/devices/INTERFACES.md` I2S "Hand-out" ("allocates nothing after New").
2. Core 1 data never lives on the heap. TinyGo's garbage collector does not scan core 1.
   Source: owner `decisions.md` "the first clean audio from our firmware" (lessons); commit cf1693a7 [LOFI-PASS-1].
