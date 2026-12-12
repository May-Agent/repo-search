SELECT c.content_hash FROM chunks c
WHERE c.kind IN (SELECT value FROM json_each(:kinds))
    AND c.ext IN (SELECT value FROM json_each(:extensions))
