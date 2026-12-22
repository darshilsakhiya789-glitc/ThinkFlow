"""Run locally without an API key: python -m unittest -v test_chat.py"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from google.genai import errors

import backend
import evidence
import gemini
import storage


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.patch = patch.multiple(storage, DATA_DIR=self.folder,
                                    DATABASE=self.folder / "test.db")
        self.patch.start()
        self.graph, self.memory = backend.build_graph()
        self.chat = storage.new_chat()

    def tearDown(self):
        self.memory.conn.close()
        self.patch.stop()
        self.temp.cleanup()

    def test_history_title_and_restart(self):
        other = storage.new_chat()
        with patch("gemini.generate", return_value=("Python is a language.", "mock")) as mock:
            backend.ask(self.graph, self.chat, "Explain Python")
            storage.touch_chat(self.chat, "Explain Python")
            backend.ask(self.graph, self.chat, "Give an example")
            self.assertIn("Explain Python", mock.call_args.args[1])
        self.assertEqual(len(backend.history(self.graph, self.chat)), 4)
        self.assertEqual(backend.history(self.graph, other), [])
        self.assertEqual(next(c["title"] for c in storage.list_chats()
                              if c["id"] == self.chat), "Explain Python")
        restarted, memory2 = backend.build_graph()
        try:
            self.assertEqual(len(backend.history(restarted, self.chat)), 4)
        finally:
            memory2.conn.close()

    def test_pdf_citation_and_refusal(self):
        storage.save_document(self.chat, "python.pdf", [
            {"page": 1, "text": "Python is a high-level programming language."}])
        legitimate = json.dumps({"blocks": [{
            "text": "Python is a high-level language.", "source": "S1",
            "quote": "Python is a high-level programming language."
        }]})
        with patch("gemini.generate", return_value=(legitimate, "mock")):
            result = backend.ask(self.graph, self.chat, "Explain the PDF")
        metadata = result["messages"][-1].additional_kwargs
        self.assertEqual(metadata["status"], "grounded")
        self.assertIn("page 1", metadata["citations"][0]["label"])
        false_quote = legitimate.replace(
            "Python is a high-level programming language.", "A made-up quotation.")
        with patch("gemini.generate", return_value=(false_quote, "mock")):
            result = backend.ask(self.graph, self.chat, "Another question")
        self.assertEqual(result["messages"][-1].additional_kwargs["status"],
                         "insufficient")

    def test_no_fabrication_after_lookup_failure(self):
        with patch("evidence.wikipedia_sources", side_effect=OSError), \
             patch("gemini.generate") as llm:
            result = backend.ask(self.graph, self.chat, "Who is Alan Turing?")
        self.assertTrue(result["error"])
        self.assertEqual(backend.history(self.graph, self.chat), [])
        llm.assert_not_called()

    def test_api_failure_does_not_duplicate_history(self):
        with patch("gemini.generate", side_effect=gemini.GeminiError("503")):
            self.assertEqual(backend.ask(self.graph, self.chat, "Hello")["error"],
                             "503")
        self.assertEqual(backend.history(self.graph, self.chat), [])
        with patch("gemini.generate", return_value=("Hello!", "mock")):
            backend.ask(self.graph, self.chat, "Hello")
        self.assertEqual(len(backend.history(self.graph, self.chat)), 2)

    def test_delete_checkpoint_and_document(self):
        storage.save_document(self.chat, "sample.pdf", [{"page": 1, "text": "Sample text"}])
        with patch("gemini.generate", return_value=("Hello!", "mock")):
            backend.ask(self.graph, self.chat, "Hello")
        self.memory.delete_thread(self.chat)
        storage.delete_chat(self.chat)
        self.assertFalse(storage.get_document(self.chat))
        self.assertEqual(backend.history(self.graph, self.chat), [])
        self.assertEqual(storage.list_chats(), [])

    def test_large_pdf_summary_samples_end(self):
        doc = {"name": "large.pdf", "chunks": [
            {"page": number, "text": "Topic text " * 220} for number in range(1, 31)]}
        sources, scope = evidence.pdf_sources(doc, "Summarize this PDF")
        self.assertIn("sampled", scope)
        self.assertIn("page 1", sources[0]["label"])
        self.assertIn("page 30", sources[-1]["label"])

    def test_auto_route(self):
        self.assertEqual(backend.route({"has_pdf": False, "question": "Who invented Python?"}), "wiki")
        self.assertEqual(backend.route({"has_pdf": False, "question": "Write Python code"}), "general")
        self.assertEqual(backend.route({"has_pdf": True, "question": "What is lexical analysis?"}), "pdf")
        self.assertEqual(backend.route({"has_pdf": False, "question": "Explain this PDF"}), "pdf")
        self.assertEqual(backend.route({"has_pdf": False, "question": "Who is the current president today?"}), "general")

    def test_stream_general_and_save_exactly_once(self):
        def mock_generate(system, prompt, **kwargs):
            kwargs["on_chunk"]("Hello ")
            kwargs["on_chunk"]("world!")
            return "Hello world!", "mock"
        with patch("gemini.generate", side_effect=mock_generate):
            events = list(backend.stream_answer(self.graph, self.chat, "Hello"))
        self.assertEqual([e["text"] for e in events if e["type"] == "text"],
                         ["Hello ", "world!"])
        self.assertEqual(events[-1], {"type": "done", "error": ""})
        messages = backend.history(self.graph, self.chat)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[-1].content, "Hello world!")

    def test_pdf_stream_valid_blocks_only(self):
        storage.save_document(self.chat, "source.pdf", [
            {"page": 1, "text": "Lexical analysis converts the program into tokens."}])
        payload = json.dumps({"blocks": [
            {"text": "Lexical analysis generates tokens.", "source": "S1",
             "quote": "Lexical analysis converts the program into tokens."},
            {"text": "Unsupported claim", "source": "S1",
             "quote": "This quote is not in the PDF."}
        ]})
        def mock_generate(system, prompt, **kwargs):
            for i in range(0, len(payload), 11):
                kwargs["on_chunk"](payload[i:i+11])
            return payload, "mock"
        with patch("gemini.generate", side_effect=mock_generate):
            events = list(backend.stream_answer(self.graph, self.chat, "Explain this PDF."))
        streamed = "".join(e["text"] for e in events if e["type"] == "text")
        self.assertIn("Lexical analysis generates tokens.", streamed)
        self.assertNotIn("Unsupported claim", streamed)
        self.assertEqual(backend.history(self.graph, self.chat)[-1].additional_kwargs["status"],
                         "insufficient")

    def test_complete_pdf_answer_and_document_removal(self):
        storage.save_document(self.chat, "source.pdf", [
            {"page": 3, "text": "Lexical analysis converts the program into tokens."}])
        payload = json.dumps({"blocks": [
            {"text": "Lexical analysis generates tokens.", "source": "S1",
             "quote": "Lexical analysis converts the program into tokens."}]})
        def mock_generate(system, prompt, **kwargs):
            for i in range(0, len(payload), 7):
                kwargs["on_chunk"](payload[i:i+7])
            return payload, "mock"
        with patch("gemini.generate", side_effect=mock_generate):
            events = list(backend.stream_answer(self.graph, self.chat, "Explain this PDF."))
        self.assertIn("[S1]", "".join(e["text"] for e in events if e["type"] == "text"))
        message = backend.history(self.graph, self.chat)[-1]
        self.assertEqual(message.additional_kwargs["status"], "grounded")
        self.assertIn("page 3", message.additional_kwargs["citations"][0]["label"])
        storage.remove_document(self.chat)
        self.assertFalse(storage.has_document(self.chat))
        self.assertTrue(backend.history(self.graph, self.chat))

    def test_interrupted_stream_not_retried_or_saved(self):
        client = MagicMock()
        def broken_stream():
            yield MagicMock(text="Partial")
            raise errors.APIError(503, {"error": {"code": 503, "message": "Unavailable"}})
        client.models.generate_content_stream.return_value = broken_stream()
        with patch("gemini.credentials", return_value=["mock"]), \
             patch("gemini.genai.Client", return_value=client):
            events = list(backend.stream_answer(self.graph, self.chat, "Hello"))
        self.assertEqual(client.models.generate_content_stream.call_count, 1)
        self.assertTrue(events[-1]["error"])
        self.assertEqual(backend.history(self.graph, self.chat), [])

    def test_gemini_fallback(self):
        client = MagicMock()
        client.models.generate_content_stream.side_effect = [
            errors.APIError(503, {"error": {"code": 503, "message": "Unavailable"}}),
            errors.APIError(503, {"error": {"code": 503, "message": "Unavailable"}}),
            iter([MagicMock(text="Fallback "), MagicMock(text="answer")])]
        with patch("gemini.credentials", return_value=["mock1", "mock2"]), \
             patch.dict("os.environ", {"GEMINI_MODEL": "primary", "GEMINI_FALLBACK_MODEL": "backup"}), \
             patch("gemini.genai.Client", return_value=client), patch("gemini.time.sleep"):
            answer, model = gemini.generate("system", "question")
        self.assertEqual(answer, "Fallback answer")
        self.assertEqual(model, "primary")
        self.assertEqual(client.models.generate_content_stream.call_count, 3)


if __name__ == "__main__":
    unittest.main()
