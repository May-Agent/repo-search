    AND (:symbol IS NULL
         OR EXISTS (SELECT 1 FROM chunk_members ms
                    WHERE ms.chunk_id = c.id AND ms.symbol GLOB :symbol))
