# Sample documents

This folder is for documents you are allowed to share.

The included `employee_handbook.txt` is fictional. It describes a made-up company, Northwind Labs, so you can demonstrate the assistant without using a real company policy. You can attach it with the clip icon in the chat box, or upload it from the sidebar.

## Add your own file

1. Copy a PDF or TXT file into this folder only if it contains no confidential information.
2. Start the app and use **Upload and process**.
3. Ask a question that the file actually answers.

Do not commit customer data, employee records, passwords, or internal Capgemini documents. The `.gitignore` file already excludes files uploaded through the app (`data/uploads/`) and the local vector database (`data/chroma_db/`). Files you place in this folder are not excluded, so review them before `git add`.

## Try these questions after uploading the sample

- What is the annual leave policy?
- How many casual leaves are allowed?
- Can I carry them forward?

The third question is a follow-up. Ask it in the same conversation, after the first question, so the assistant can use the conversation memory.
