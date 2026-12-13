# Smart PDF Assistant

Assistant RAG 100 % local pour discuter avec vos documents PDF.
Vos fichiers ne quittent jamais votre machine : le modèle tourne dans Ollama.

## Utilisation

1. Chaque nouvelle conversation commence par le **chargement d'un PDF** (jusqu'à 5 fichiers, 200 Mo max).
2. Une fois le traitement terminé, **posez vos questions** en langage naturel. Les réponses citent leurs sources `[1]`, `[2]`... ; dépliez « Recherche dans le document » pour lire les extraits et leurs pages.
3. Vous pouvez ajouter d'autres PDF à la conversation avec le trombone de la zone de saisie.

## Fonctionnalités

| Élément | Rôle |
|---|---|
| Trombone | Ajouter des PDF à la conversation |
| Outils | Commandes `Résumé`, `Points-clés`, `Quiz`, `Expliquer` |
| Réglages | Modèle Ollama, température, nombre d'extraits, taille des extraits, sources |
| Micro | Poser la question à la voix (transcription locale Whisper) |
| Profils | *Smart PDF Assistant* (précis), *Mode pédagogue*, *Mode analyste* |
| Historique | Les conversations sont sauvegardées et reprennent avec leurs PDF |

## Pile technique

Chainlit, LangChain, Ollama (`llama3.1`, `nomic-embed-text`), Chroma, SQLite.

Les PDF scannés (images) doivent d'abord passer par un OCR, par exemple `ocrmypdf entree.pdf sortie.pdf`.
