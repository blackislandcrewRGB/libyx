# Contributing to Libyx

Bug reports and ideas are welcome. Libyx is made by one person, so answers can
take a while.

## Reporting a bug

Open an issue and say:

- what you did, what you expected and what happened;
- which version of Libyx and which operating system you use;
- which provider and model you had chosen, if it concerns a translation.

**Do not attach books, and never paste an API key.** If a particular book causes
the problem, describe its shape instead: the format, roughly how many chapters
it has, and what is unusual about it. Libyx can write a report for you under
Settings → Report a bug. Read it through before you post it, because issues are
public.

## Code

Please open an issue and wait for an answer before you write code. Pull requests
that have not been discussed may be closed without review.

Accepted changes are carried into the private development repository by hand and
show up here with the next release. You are credited in that commit.

- `npm run verify` must pass.
- A bug fix comes with a test that fails without it.
- Interface texts are changed in `src/i18n/locales/en.json` and in the matching
  fallback in `index.html`. Leave the other languages alone; they are generated
  before each release.
- Tests use invented text. Do not add passages, titles or files from real books.

By contributing you confirm that you wrote the change yourself or have the right
to submit it, and that it is licensed under the same terms as Libyx: the GNU
Affero General Public License, version 3 or later.
