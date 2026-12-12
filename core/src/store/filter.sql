    AND (:paths IS NULL OR c.path IN (SELECT value FROM json_each(:paths)))
    AND (:extensions IS NULL OR c.ext IN (SELECT value FROM json_each(:extensions)))
    AND (:kinds IS NULL
         OR c.kind IN (SELECT value FROM json_each(:kinds))
         OR EXISTS (SELECT 1 FROM chunk_members m
                    WHERE m.chunk_id = c.id
                      AND m.kind IN (SELECT value FROM json_each(:kinds))))
    AND (:symbol IS NULL
         OR EXISTS (SELECT 1 FROM chunk_members m
                    WHERE m.chunk_id = c.id AND m.symbol GLOB :symbol))
