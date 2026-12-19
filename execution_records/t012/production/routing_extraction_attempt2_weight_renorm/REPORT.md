# T012-B GPU attempt 2 — BF16 weight renormalization gate

Failed on first record: serialize_routing_trace used atol=1e-4 while the runtime MoE BF16-compatible gate uses atol/rtol=1e-3. Corrective fix aligns the serializer; one relaunch under the same owner GPU envelope.
