SELECT rowid FROM fts
WHERE fts MATCH :query
    AND rowid IN (SELECT value FROM json_each(:ids))
ORDER BY rowid
