# Security

Please do not report security problems in a public issue.

Use **Security → Report a vulnerability** in this repository, or write to
blackislandcrew+libyx@gmail.com with "security" in the subject. Say what you
found, how to reproduce it and which version you used. Leave out real API keys
and books.

Only the latest release receives fixes. The app updates itself.

## What matters most

- A book, PDF or web page that can run code, read files or reach the network
  through Libyx.
- Anything that exposes stored API keys or sends them to the wrong address.
- Anything that lets someone else supply an update to the app.

API keys are stored in a file that only your own user account can read. They are
not encrypted by Libyx, so a program that already runs as you can read them.
That is a known limit, not a vulnerability.
