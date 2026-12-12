SELECT DISTINCT c.content_hash FROM chunks c
WHERE c.ext IN (SELECT value FROM json_each(:extensions))
