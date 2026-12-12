SELECT c.content_hash FROM chunks c
WHERE c.kind IN (SELECT value FROM json_each(:kinds))
