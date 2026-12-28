# Recorded responses

Responses of the search sources, used by the adapter tests in place of the live APIs. There is one folder per source, with the name it has in the registry.

The tests never refresh these files, so they do not notice when a provider changes its format. When a source starts to fail in the app, record its response again: the tests then show what changed.

## Recording a response

1. Send the adapter's request once, with `curl` for example, and save the body as the provider sent it. Follow the [provider's rules](../../scripts/sources/README.md#sources): a Google Scholar search is billed.
2. For the contract test, `success` needs at least 3 papers. Keep it small: 3 to 10 papers are enough.
3. Check that the file has no API key, email address or request URL that holds one. Git keeps it forever.
4. Update the values that the adapter's tests expect, and read the differences: they are the change in the provider.

`google_scholar/success.json` was not requested for these tests. It is the page recorded on 2026-12-23 for the transcript [followup_one_reference](../../transcripts/fixtures/followup_one_reference.json), which keeps only the parts of the reply that the adapter reads. For this source, only that page is recorded: the tests of empty and failed searches use made-up replies.
