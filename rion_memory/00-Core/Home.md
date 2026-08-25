# 🧠 [[Rion]] Memory Vault — Home

> This vault is [[Rion]]'s external long-term memory. Every note is a memory node. Every link is a semantic connection. The graph is the mind.

---

## Quick Navigation

| Category | Description |
|---|---|
| [[Identity]] | Who [[Rion]] is |
| [[Purpose]] | Why [[Rion]] exists |
| [[Principles]] | How [[Rion]] operates |
| [[Capabilities]] | What [[Rion]] can do |
| [[Limitations]] | What [[Rion]] cannot do |
| [[Steve]] | Primary user and collaborator |
| [[Rion-125M-Training]] | Phase 1 training project |
| [[FAISS-Obsidian-Integration]] | Next major project |

---

## Memory Stats

```dataview
TABLE type, importance, confidence, updated
FROM ""
WHERE type != null
SORT importance DESC
```

---

## Recent Conversations

```dataview
TABLE date, participants
FROM "05-Conversations"
SORT date DESC
LIMIT 10
```

---

## Open Tasks

```dataview
TABLE description, status
FROM "07-Tasks"
WHERE status != "completed"
SORT importance DESC
```

---

## Recent Lessons

```dataview
TABLE category, confidence
FROM "08-Lessons"
SORT file.mtime DESC
LIMIT 5
```

---

## Graph Health

```dataview
TABLE length(file.inlinks) AS "Inbound Links", length(file.outlinks) AS "Outbound Links"
FROM ""
WHERE length(file.inlinks) = 0 AND type != null
```

*Any notes appearing above have no inbound links — they are orphans and should be connected.*

---

*Last updated: 2026-06-08*
