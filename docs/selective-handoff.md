# Selective handoff (V07, strategy D)

This opt-in experiment schedules evidence for the [V05 verifier](research-handoff.md).
It imports no camera clients, performs no motion or capture and changes no live
pipeline. Omitting the policy leaves single-camera processing unchanged. It
requires separate qualification of each camera pair before physical evaluation.

## Driver contract

1. Bind the last observed Rider target and verified loss from W1. Pin an
   opaque episode and request ID, the Rider stream, and one secondary stream
   (`loona` or `xiaomi`). Match session, epoch and pipeline revision per
   producer. Keep the W1 memory epoch distinct from the stream epoch. Start
   a fresh `SelectiveHandoff(loss, window)` per loss. Never supply labels,
   future visibility, candidate statistics or a scenario ID to the scheduler.
2. Drive a single serialized event loop on the host monotonic clock. Even
   without images, schedule `tick(policy.ask_at, probe)` and the deadline.
   Pass the actual delivery time on a delayed wake-up. The timer reserves
   `response_ms` from the deadline for the first useful answer. Estimate
   this bound separately for each profile, including dispatch and analysis.
   The 300 ms wait and 500 ms maximum age are development defaults.
3. The probe reads a cached boolean about source availability, without
   fetching an image. None, false or a transport error leaves the Rider
   path open. A returned Ask authorizes **one** bounded request to an
   injected provider. Stop pulling when pending becomes None, the provider
   limit is reached, or the deadline passes. Use at most three arrivals
   strictly after ASK by host reception, just as in C. Optical exposure
   must independently satisfy V05 freshness and loss-window checks.
4. Bind each arrival to its original request and validated V04 stream.
   Call `begin(now, header)` before extracting features. A false result
   means drop, without retry. One slot admits either camera. A busy slot
   consumes no further work and queues nothing. Pass that same header
   object to `finish(completion_ms, header, evidence)`, or pass None for
   failed evidence. The driver owns the worker, enforces the request limit
   and interrupts outstanding work on cancellation, deadline or terminal
   decision. Call `cancel(now)` on stream loss, restart or revision change.
   Late callbacks cannot update the decision. For simultaneous events use
   cancellation first, then an already admitted completion, then the
   deadline timer, then new arrivals. At the ASK timer a local recovery
   has priority. On a reception tie after ASK use secondary first, then
   sequence and frame ID.
5. The event history has incremental costs in user-configured units.
   Only admission pays analysis cost, including failed or cancelled work.
   Probes and ASK have separate costs. The verifier contributes no second
   charge. One decision per episode is scored against separate labels.
   Hardware use, stream cost and inference latency need independent
   measurements. Counts from a metadata replay do not establish savings.

Run `python -m pytest -q tests/test_selective_handoff.py` from the module.
The tests use synthetic headers, a virtual clock and fake availability only.
