SELECT DISTINCT c.content_hash FROM chunk_members m
JOIN chunks c ON c.id = m.chunk_id
WHERE m.symbol GLOB :symbol
