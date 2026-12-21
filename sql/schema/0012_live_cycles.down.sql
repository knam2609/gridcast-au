-- Reverts 0012_live_cycles (refused by the split checks while any post row exists).

DROP TRIGGER model_runs_post_trg ON model_runs;
DROP TRIGGER anomalies_post_trg ON anomalies;
DROP TRIGGER forecast_intervals_post_trg ON forecast_intervals;
DROP TRIGGER forecasts_post_trg ON forecasts;
DROP FUNCTION refuse_post_change();
DROP TRIGGER post_anomaly_intervals_layer_trg ON post_anomaly_intervals;
DROP TRIGGER post_quantiles_layer_trg ON post_quantiles;
DROP TRIGGER live_cycles_layer_trg ON live_cycles;
DROP TABLE live_cycles;
DROP TABLE post_anomaly_intervals;
DROP TABLE post_quantiles;
ALTER TABLE anomalies DROP CONSTRAINT anomalies_split_check;
ALTER TABLE anomalies ADD CONSTRAINT anomalies_split_check CHECK (split IN ('dev', 'holdout'));
ALTER TABLE publications DROP CONSTRAINT publications_split_check;
ALTER TABLE publications ADD CONSTRAINT publications_split_check
    CHECK (split IN ('dev', 'holdout'));
