# app/server_parts

`app/chat_server.py` keeps only the process entry point (`parse_args`, server
startup) and the composed `ChatRequestHandler`. Feature logic lives here, one
module per aspect, so a change to a feature stays in one small file instead of a
40,000-line script.

The split follows the feature requirements in `prompts/*.prompt`:

| Module | Responsibility | Prompt source |
| --- | --- | --- |
| `core.py` | Shared imports, paths, command catalogue, tiny helpers | shared |
| `english_corner.py` | Vocabulary ranges and settings | `english_corner.prompt` |
| `news.py` | News article fetch, Medium feed, source queries | `news.prompt` |
| `news_research.py` | `/research_with_the_news` planning and searches | `research_with_the_news.prompt` |
| `docs.py` | MDN and Britannica search | `mdn.prompt`, `britanica.prompt` |
| `brave_search.py` | search.brave.com result fetching and link resolution | `brave_search.prompt` |
| `stock.py` | Quotes, ETF holdings, company profiles | `stock.prompt` |
| `robinhood.py` | Robinhood MCP client and reports | `robinhood.prompt` |
| `zillow.py` | Zillow MCP nearby listings | `zillow.prompt` |
| `podcast.py` | `/ai_news_podcast` planning | `ai_cohosted_podcast.prompt` |
| `books.py` | `/write_a_book`, PDF books, Manning ebooks, PDF graphs | `write_a_book.prompt`, `pdf_books.prompt` |
| `pdfbook.py` | PDF book trunk learning and scoped chat sessions | `pdf_books.prompt` |
| `kindle.py` | Kindle Cloud Reader cache, OCR, page turns, and book list | `kindle.prompt` |
| `kindlebook.py` | Kindle book trunk learning and scoped chat sessions | `kindle.prompt` |
| `retrieval.py` | Corpus loading, news/article learning, chunk helpers | `chat_common.prompt`, `news.prompt` |
| `tts.py` | Local text-to-speech cache and engines | `news.prompt` |
| `stackoverflow.py` | Stack Overflow search and answers | `stackoverflow.prompt` |
| `wikivoyage.py` | Wikivoyage search and full articles | `wikivoyage.prompt` |
| `map.py` | Geocoding, nearby places, restaurants, routes | `map.prompt` |
| `game.py` | Map explorer games and place modals | `game.prompt`, `games/*.prompt` |
| `periodic_table.py` | Periodic-table element descriptions | `games/periodic_table.prompt` |
| `changelog.py` | `.logs` summary pages | `changelog.prompt` |
| `system_design.py` | System Design and Architecture topic list and Markdown reader | `system_design_and_architecture.prompt` |
| `mathtutor.py` | Math tutor uploads and practice problems | `mathtutor.prompt` |
| `command_config.py` | Command argument catalogues and documentation URLs | multiple |
| `translation.py` | Paragraph translation helpers | `translation.prompt` |
| `code.py` | Code-snippet explanation prompts | `code_snippet_block.prompt` |
| `video.py` | Video chat state, summaries, learn jobs, and realtime transcript timelines | `youtube.prompt` |
| `image.py` | Image attachments and vision-model selection | `image.prompt` |
| `youtube.py` | Bookmarks and YouTube result helpers | `youtube.prompt` |
| `config.py` | Model names and feature limits | `main_llm_models_update.prompt` |
| `programming.py` | Coding-question and language detection | `programming*.prompt` |
| `github.py` | GitHub code-snippet fallback | `programming*.prompt` |
| `programming_docs.py` | Official Go, Rust, and PHP documentation lookups | `performance_improvement.prompt`, `programming*.prompt` |
| `moonbit.py` | MoonBit documentation index search and page extraction | `moonbit.prompt` |
| `code_meditate.py` | App and `chat.py` source-tree chunking and `.chat/code_meditate` trunks | `code_meditate.prompt` |
| `exa.py` | Exa MCP web search, result parsing, and answer prompts | `exa.prompt` |
| `parallel_ai.py` | Parallel AI MCP web search, result parsing, and answer prompts | `parallel_ai.prompt` |
| `claude_university.py` | claude.com and academy.claude.com sitemap ranking and page extraction | `claude_university.prompt` |
| `sat.py` | PineSAT question-bank search, caching, domain navigation, and teacher analysis | `sat.prompt` |
| `conversation.py` | Follow-up rewriting and conversation memory | `chat_common.prompt` |
| `answer.py` | Answer block splitting and source annotations | `chat_common.prompt` |
| `article.py` | Article loading, section routing, iterative evidence | `article_loading.prompt`, `article_based_question_and_answer.prompt` |
| `simplify.py` | Simple-English article rewrites | `article_loading.prompt` |
| `library.py` | Gutenberg, Open Library, Internet Archive | `project_gutenberg.prompt`, `openlibrary.prompt`, `internet_archive.prompt` |
| `directory_anthem.py` | Anthem provider directory | `anthem_bluecross.prompt` |
| `directory_uhc.py` | UnitedHealthcare provider directory | `united_healthcare.prompt` |
| `state.py` | Server-side `ChatState`, lazy shared corpus, and answer streaming | `chat_common.prompt`, `chatgpt_like_experience.prompt` |
| `sessions.py` | Per-browser-tab chat sessions and `.chat/session/<id>` persistence | `chatgpt_like_experience.prompt` |
| `reddit.py` | Reddit search and thread extraction | `reddit.prompt` |
| `handler_core.py` | HTTP routes, static files, shared response helpers | shared |
| `handler_ask.py` | Question and slash-command dispatch | `chat_common.prompt` |
| `handler_directory.py` | Anthem and UnitedHealthcare requests | `anthem_bluecross.prompt`, `united_healthcare.prompt` |
| `handler_research.py` | Deep research and news research requests | `deep_research_mode.prompt`, `research_with_the_news.prompt` |
| `handler_books.py` | Book and PDF requests | `write_a_book.prompt`, `pdf_books.prompt` |
| `handler_kindle.py` | Kindle open/page/learn/chat requests | `kindle.prompt` |
| `handler_youtube.py` | YouTube, transcript, and learn requests | `youtube.prompt` |
| `handler_commands_a.py` | News, docs, travel, map commands | `news.prompt`, `map.prompt`, `game.prompt`, `stackoverflow.prompt`, `wikivoyage.prompt` |
| `handler_commands_b.py` | Reddit, finance, library, podcast commands | `reddit.prompt`, `stock.prompt`, `robinhood.prompt`, `zillow.prompt`, `project_gutenberg.prompt`, `openlibrary.prompt`, `internet_archive.prompt`, `ai_cohosted_podcast.prompt` |
| `handler_commands_c.py` | Article, dictionary, code, video, settings commands | `article_loading.prompt`, `dictionary.prompt`, `code_snippet_block.prompt`, `programming*.prompt`, `youtube.prompt` |
| `handler_moonbit.py` | MoonBit documentation mode requests | `moonbit.prompt` |
| `handler_code_meditate.py` | App source-tree meditation mode | `code_meditate.prompt` |
| `handler_exa.py` | Online-mode weighted routing (Keenable/Ornith web search/Exa/Parallel AI) and Exa web-search mode | `exa.prompt`, `chatgpt_like_experience.prompt` |
| `handler_minimum_open_search.py` | `/minimum_open_search` keyless answers from Google News RSS, article extraction, Wikipedia/Wikidata, and OpenStreetMap | `minimum_open_search.prompt` |
| `handler_parallel_ai.py` | `/parallel_ai ask` web-search answers | `parallel_ai.prompt` |
| `handler_claude_university.py` | Claude source knowledge-mode requests | `claude_university.prompt` |
| `handler_sat.py` | PineSAT SAT math question-bank mode requests | `sat.prompt` |
| `handler_system_design.py` | System Design and Architecture reading-mode requests | `system_design_and_architecture.prompt` |

## Dependency direction

Each feature module imports `core` for shared imports and paths. Feature-to-
feature imports are explicit and placed at the bottom of the generated module so
two features can depend on each other without an import cycle. `handler_*`
modules only import the feature helpers they use and are mixed into the single
`ChatRequestHandler` in `app/chat_server.py`.

## Verification

After a change, run:

```sh
python3 -m py_compile app/chat_server.py app/server_parts/*.py
python3 app/chat_server.py --no-prewarm --port 8877
curl http://127.0.0.1:8877/api/state
```
