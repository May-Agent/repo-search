UNION
SELECT c.content_hash FROM chunk_members m
JOIN chunks c ON c.id = m.chunk_id
WHERE m.kind IN (SELECT value FROM json_each(:kinds))
    AND c.ext IN (SELECT value FROM json_each(:extensions))
