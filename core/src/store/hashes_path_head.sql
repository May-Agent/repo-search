SELECT DISTINCT c.content_hash FROM chunks c
WHERE c.path IN (SELECT value FROM json_each(:paths))
