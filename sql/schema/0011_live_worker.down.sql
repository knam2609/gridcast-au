-- Reverts 0011_live_worker.

DROP TRIGGER live_ticks_layer_trg ON live_ticks;
DROP TABLE live_ticks;
