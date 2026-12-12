SELECT c.content_hash, c.id FROM chunks c
WHERE c.content_hash IN (SELECT unhex(value) FROM json_each(:hashes))
