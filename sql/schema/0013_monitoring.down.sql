-- Reverts 0013_monitoring.
DROP TABLE monitor_alarms;
DROP FUNCTION refuse_alarm_rewrite();
DROP TABLE monitor_days;
