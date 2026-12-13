# 📄 Smart PDF Assistant

Assistant **RAG 100 % local** pour discuter avec vos documents PDF.
Vos fichiers ne quittent jamais votre machine : le modèle tourne dans **Ollama**.

## Comment l'utiliser

1. **Chargez un PDF** avec le trombone 📎 (ou cliquez sur une suggestion : l'assistant vous le demandera).
2. **Posez vos questions** en langage naturel — la réponse cite ses sources `[1]`, `[2]`… cliquez sur *Source n* pour voir l'extrait et la page.
3. Vous pouvez ajouter **plusieurs PDF** dans la même conversation : ils sont interrogés ensemble.

## Fonctionnalités

| Élément | Rôle |
|---|---|
| 📎 Pièce jointe | Ajouter un ou plusieurs PDF (200 Mo max) |
| ⌘ Commandes | `Résumé`, `Points-clés`, `Quiz`, `Expliquer` |
| ⚙️ Réglages | Modèle Ollama, température, nombre d'extraits, taille des extraits, sources |
| 🎙️ Micro | Poser la question à la voix (transcription locale Whisper) |
| ▾ Profils | *Smart PDF Assistant* (précis), *Mode pédagogue*, *Mode analyste* |
| 🗂️ Historique | Vos conversations sont sauvegardées et reprennent avec leurs PDF |

## Pile technique

Chainlit · LangChain · Ollama (`llama3.1`, `nomic-embed-text`) · Chroma · SQLite

> Les PDF scannés (images) doivent d'abord passer par un OCR, par ex. `ocrmypdf entree.pdf sortie.pdf`.
