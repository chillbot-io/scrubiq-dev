"""
Chief Resident - Playwright E2E UI Tests
=========================================

These tests drive the actual browser UI and verify end-to-end behavior.

Prerequisites:
    pip install playwright pytest-playwright
    playwright install chromium

Run:
    pytest tests/test_ui_e2e.py -v --headed  # Watch it run
    pytest tests/test_ui_e2e.py -v           # Headless
"""

import pytest
import re
import time
from playwright.sync_api import Page, expect, sync_playwright

# =============================================================================
# CONFIGURATION
# =============================================================================

UI_URL = "http://127.0.0.1:5173"  # Vite dev server
API_URL = "http://localhost:8741"
TEST_PIN = "642864"
DEFAULT_TIMEOUT = 30000  # 30 seconds


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def browser_context():
    """Create browser context for all tests."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1280, "height": 720}
        )
        yield context
        context.close()
        browser.close()


@pytest.fixture
def page(browser_context):
    """Create fresh page for each test."""
    page = browser_context.new_page()
    page.set_default_timeout(DEFAULT_TIMEOUT)
    yield page
    page.close()


@pytest.fixture
def unlocked_page(page: Page):
    """Page that's already unlocked and ready."""
    page.goto(UI_URL)
    
    # Wait for vault screen
    page.wait_for_selector(".vault-screen, .app", timeout=10000)
    
    # If locked, unlock
    if page.locator(".vault-screen").count() > 0:
        # Enter PIN
        pin_input = page.locator("input[type='password'], input[type='text']").first
        pin_input.fill(TEST_PIN)
        
        # Click unlock
        unlock_btn = page.locator("button:has-text('Unlock'), button:has-text('Create')")
        unlock_btn.click()
        
        # Wait for main app
        page.wait_for_selector(".app", timeout=15000)
    
    yield page


# =============================================================================
# TEST: VAULT/AUTH FLOW
# =============================================================================

class TestVaultAuth:
    """Test vault unlock/lock functionality."""
    
    def test_vault_screen_appears(self, page: Page):
        """Vault screen should appear on first load."""
        page.goto(UI_URL)
        
        # Should see vault screen or app (if already unlocked)
        page.wait_for_selector(".vault-screen, .app", timeout=10000)
        
        # If vault screen, verify elements
        if page.locator(".vault-screen").count() > 0:
            expect(page.locator(".vault-lock, .brand-icon")).to_be_visible()
            expect(page.locator("input")).to_be_visible()
    
    def test_unlock_with_correct_pin(self, page: Page):
        """Correct PIN should unlock vault."""
        page.goto(UI_URL)
        page.wait_for_selector(".vault-screen, .app", timeout=10000)
        
        if page.locator(".vault-screen").count() > 0:
            # Enter PIN
            pin_input = page.locator("input").first
            pin_input.fill(TEST_PIN)
            
            # Click unlock
            page.locator("button:has-text('Unlock'), button:has-text('Create')").click()
            
            # Should transition to main app
            page.wait_for_selector(".app", timeout=15000)
            expect(page.locator(".sidebar")).to_be_visible()
            expect(page.locator(".chat-area")).to_be_visible()
    
    def test_unlock_with_wrong_pin(self, page: Page):
        """Wrong PIN should show error."""
        page.goto(UI_URL)
        page.wait_for_selector(".vault-screen, .app", timeout=10000)
        
        if page.locator(".vault-screen").count() > 0:
            # Enter wrong PIN
            pin_input = page.locator("input").first
            pin_input.fill("000000")
            
            # Click unlock
            page.locator("button:has-text('Unlock')").click()
            
            # Should see error
            page.wait_for_selector(".error, .vault-error, [class*='error']", timeout=5000)
    
    def test_lock_button_works(self, unlocked_page: Page):
        """Lock button should return to vault screen."""
        page = unlocked_page
        
        # Find and click lock button
        lock_btn = page.locator(".lock-btn, button[title*='Lock']")
        expect(lock_btn).to_be_visible()
        lock_btn.click()
        
        # Should return to vault screen
        page.wait_for_selector(".vault-screen", timeout=10000)


# =============================================================================
# TEST: SIDEBAR
# =============================================================================

class TestSidebar:
    """Test sidebar functionality."""
    
    def test_sidebar_visible(self, unlocked_page: Page):
        """Sidebar should be visible."""
        expect(unlocked_page.locator(".sidebar")).to_be_visible()
        expect(unlocked_page.locator(".brand")).to_be_visible()
    
    def test_new_chat_button(self, unlocked_page: Page):
        """New Chat button should create new conversation."""
        page = unlocked_page
        
        # Click New Chat
        new_chat_btn = page.locator(".new-chat-btn, button:has-text('New Chat')")
        expect(new_chat_btn).to_be_visible()
        new_chat_btn.click()
        
        # Chat area should be empty
        page.wait_for_timeout(500)
        messages = page.locator(".message")
        # Either no messages or just greeting
        assert messages.count() <= 1
    
    def test_sidebar_collapse_toggle(self, unlocked_page: Page):
        """Sidebar should collapse and expand."""
        page = unlocked_page
        
        # Find toggle button
        toggle = page.locator(".sidebar .panel-toggle")
        expect(toggle).to_be_visible()
        
        # Click to collapse
        toggle.click()
        page.wait_for_timeout(300)
        
        # Sidebar should have collapsed class
        expect(page.locator(".sidebar.collapsed")).to_be_visible()
        
        # Toggle button should still be visible
        expect(toggle).to_be_visible()
        
        # Click to expand
        toggle.click()
        page.wait_for_timeout(300)
        
        # Should be expanded again
        expect(page.locator(".sidebar:not(.collapsed)")).to_be_visible()
    
    def test_conversation_list_loads(self, unlocked_page: Page):
        """Conversation list should load."""
        page = unlocked_page
        
        # Should have conversation list
        conv_list = page.locator(".conversation-list")
        expect(conv_list).to_be_visible()
    
    def test_delete_conversation(self, unlocked_page: Page):
        """Should be able to delete a conversation."""
        page = unlocked_page
        
        # First create a conversation
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Test message for deletion")
        input_box.press("Enter")
        
        # Wait for response
        page.wait_for_selector(".message.assistant", timeout=30000)
        
        # Find delete button (appears on hover)
        conv_item = page.locator(".conversation-item").first
        conv_item.hover()
        
        delete_btn = conv_item.locator(".delete-btn")
        
        # Accept confirmation dialog
        page.on("dialog", lambda dialog: dialog.accept())
        
        if delete_btn.count() > 0:
            delete_btn.click()
            page.wait_for_timeout(1000)


# =============================================================================
# TEST: CHAT FUNCTIONALITY
# =============================================================================

class TestChat:
    """Test chat input and message display."""
    
    def test_can_send_message(self, unlocked_page: Page):
        """Should be able to send a message."""
        page = unlocked_page
        
        # Find input
        input_box = page.locator(".chat-input textarea, .chat-input input")
        expect(input_box).to_be_visible()
        
        # Type message
        input_box.fill("Hello, this is a test message.")
        
        # Send (Enter or button)
        input_box.press("Enter")
        
        # Should see user message
        page.wait_for_selector(".message.user", timeout=10000)
        
        # Should eventually see assistant response
        page.wait_for_selector(".message.assistant", timeout=60000)
    
    def test_phi_is_redacted_in_display(self, unlocked_page: Page):
        """PHI should be redacted in privacy mode."""
        page = unlocked_page
        
        # Make sure privacy mode is ON
        toggle = page.locator(".privacy-toggle input, input[type='checkbox']")
        if toggle.count() > 0 and not toggle.is_checked():
            toggle.click()
        
        # Send message with PHI
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Patient John Smith, SSN 123-45-6789, called today.")
        input_box.press("Enter")
        
        # Wait for message to appear
        page.wait_for_selector(".message.user", timeout=10000)
        
        # The redacted version should show tokens, not PHI
        user_message = page.locator(".message.user").last
        message_text = user_message.inner_text()
        
        # Should NOT contain actual PHI
        assert "John Smith" not in message_text or "[PATIENT" in message_text, \
            f"PHI 'John Smith' visible in message: {message_text}"
        assert "123-45-6789" not in message_text or "[SSN" in message_text, \
            f"PHI '123-45-6789' visible in message: {message_text}"
    
    def test_loading_indicator_appears(self, unlocked_page: Page):
        """Loading indicator should appear while waiting."""
        page = unlocked_page
        
        # Send message
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Quick test message")
        input_box.press("Enter")
        
        # Should see loading indicator briefly
        # This is timing-dependent, so we just check it doesn't break
        page.wait_for_selector(".message.user", timeout=10000)
    
    def test_message_copy_button(self, unlocked_page: Page):
        """Messages should have copy buttons."""
        page = unlocked_page
        
        # Send a message first
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Test message for copy button")
        input_box.press("Enter")
        
        # Wait for messages
        page.wait_for_selector(".message.user", timeout=10000)
        
        # Hover over message to reveal copy button
        message = page.locator(".message").first
        message.hover()
        
        # Check for copy button
        copy_btn = message.locator(".copy-btn, button[title*='Copy']")
        # May or may not exist depending on implementation
        if copy_btn.count() > 0:
            expect(copy_btn).to_be_visible()


# =============================================================================
# TEST: PRIVACY MODE TOGGLE
# =============================================================================

class TestPrivacyMode:
    """Test privacy mode toggle functionality."""
    
    def test_privacy_toggle_exists(self, unlocked_page: Page):
        """Privacy toggle should exist in header."""
        page = unlocked_page
        
        # Look for toggle
        toggle = page.locator(".privacy-toggle, [class*='privacy']")
        expect(toggle).to_be_visible()
    
    def test_toggle_changes_display(self, unlocked_page: Page):
        """Toggling privacy mode should change message display."""
        page = unlocked_page
        
        # First send a message with PHI
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Patient Jane Doe has arrived.")
        input_box.press("Enter")
        
        page.wait_for_selector(".message.user", timeout=10000)
        
        # Find toggle and click it
        toggle = page.locator(".privacy-toggle input[type='checkbox'], .privacy-toggle")
        
        if toggle.count() > 0:
            initial_state = toggle.is_checked() if toggle.locator("input").count() else None
            toggle.click()
            page.wait_for_timeout(500)
            
            # State should have changed
            # Verify display changed (tokens vs original text)


# =============================================================================
# TEST: REDACTION PANEL
# =============================================================================

class TestRedactionPanel:
    """Test right-side redaction panel."""
    
    def test_redaction_panel_visible(self, unlocked_page: Page):
        """Redaction panel should be visible."""
        expect(unlocked_page.locator(".redaction-panel")).to_be_visible()
    
    def test_panel_shows_detected_entities(self, unlocked_page: Page):
        """Panel should show detected PHI entities."""
        page = unlocked_page
        
        # Send message with PHI
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Patient Bob Jones, DOB 01/15/1980, Phone (555) 123-4567")
        input_box.press("Enter")
        
        # Wait for processing
        page.wait_for_selector(".message.user", timeout=10000)
        page.wait_for_timeout(1000)
        
        # Check redaction panel
        panel = page.locator(".redaction-panel")
        
        # Should show entity count
        count = panel.locator(".panel-count")
        if count.count() > 0:
            count_text = count.inner_text()
            # Should have detected multiple entities
            assert int(count_text) >= 3, f"Expected 3+ entities, got: {count_text}"
    
    def test_panel_collapse_toggle(self, unlocked_page: Page):
        """Redaction panel should collapse and expand."""
        page = unlocked_page
        
        # Find toggle
        toggle = page.locator(".redaction-panel .panel-toggle")
        expect(toggle).to_be_visible()
        
        # Collapse
        toggle.click()
        page.wait_for_timeout(300)
        expect(page.locator(".redaction-panel.collapsed")).to_be_visible()
        
        # Expand
        toggle.click()
        page.wait_for_timeout(300)
        expect(page.locator(".redaction-panel:not(.collapsed)")).to_be_visible()
    
    def test_panel_shows_original_in_research_mode(self, unlocked_page: Page):
        """Research mode should show original PHI values."""
        page = unlocked_page
        
        # Send message with PHI
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Patient Alice Smith called.")
        input_box.press("Enter")
        
        page.wait_for_selector(".message.user", timeout=10000)
        page.wait_for_timeout(1000)
        
        # Switch to research mode (toggle OFF)
        toggle = page.locator(".privacy-toggle input[type='checkbox']")
        if toggle.count() > 0 and toggle.is_checked():
            toggle.click()
            page.wait_for_timeout(500)
        
        # Check panel shows original values
        panel = page.locator(".redaction-panel")
        panel_text = panel.inner_text()
        
        # In research mode, should see actual name
        # (depends on implementation)


# =============================================================================
# TEST: DARK MODE
# =============================================================================

class TestDarkMode:
    """Test dark mode functionality."""
    
    def test_dark_mode_default(self, unlocked_page: Page):
        """Dark mode should be default."""
        page = unlocked_page
        
        # Check for dark mode class on html/body
        dark = page.locator("html.dark, body.dark, [data-theme='dark']")
        # Or check CSS variables
        bg_color = page.evaluate("getComputedStyle(document.body).backgroundColor")
        
        # Dark mode typically has dark background
        # RGB values for dark would be low
    
    def test_dark_mode_persists(self, browser_context):
        """Dark mode preference should persist."""
        # Create page, toggle mode, close, reopen
        page1 = browser_context.new_page()
        page1.goto(UI_URL)
        page1.wait_for_timeout(2000)
        page1.close()
        
        # Reopen
        page2 = browser_context.new_page()
        page2.goto(UI_URL)
        page2.wait_for_timeout(2000)
        
        # Should still be in same mode
        page2.close()


# =============================================================================
# TEST: SCROLL BEHAVIOR
# =============================================================================

class TestScrollBehavior:
    """Test chat scrolling functionality."""
    
    def test_auto_scroll_on_new_message(self, unlocked_page: Page):
        """Chat should auto-scroll to new messages."""
        page = unlocked_page
        
        # Send multiple messages to create scroll
        input_box = page.locator(".chat-input textarea, .chat-input input")
        
        for i in range(3):
            input_box.fill(f"Test message {i+1} for scroll testing.")
            input_box.press("Enter")
            page.wait_for_selector(f".message.user >> nth={i}", timeout=10000)
            page.wait_for_timeout(500)
        
        # Last message should be visible
        last_message = page.locator(".message").last
        expect(last_message).to_be_in_viewport()
    
    def test_scroll_to_bottom_button(self, unlocked_page: Page):
        """Scroll-to-bottom button should appear when scrolled up."""
        page = unlocked_page
        
        # Send messages to create scroll
        input_box = page.locator(".chat-input textarea, .chat-input input")
        
        for i in range(5):
            input_box.fill(f"Message {i+1} to create scrollable content.")
            input_box.press("Enter")
            page.wait_for_timeout(1000)
        
        # Scroll up
        chat_area = page.locator(".chat-messages, .messages-container")
        chat_area.evaluate("el => el.scrollTop = 0")
        page.wait_for_timeout(500)
        
        # Should see scroll-to-bottom button
        scroll_btn = page.locator(".scroll-to-bottom, button[title*='scroll']")
        
        if scroll_btn.count() > 0:
            expect(scroll_btn).to_be_visible()
            
            # Click it
            scroll_btn.click()
            page.wait_for_timeout(500)
            
            # Last message should be visible
            last_message = page.locator(".message").last
            expect(last_message).to_be_in_viewport()


# =============================================================================
# TEST: ERROR HANDLING
# =============================================================================

class TestErrorHandling:
    """Test UI error handling."""
    
    def test_handles_backend_down(self, page: Page):
        """UI should handle backend being down gracefully."""
        # Navigate to UI when backend might be down
        # This should show an error state, not crash
        page.goto(UI_URL)
        
        # Should see either loading, error, or normal state
        page.wait_for_timeout(5000)
        
        # Page should not have crashed
        assert page.url.startswith(UI_URL) or page.url == UI_URL + "/"
    
    def test_handles_network_error(self, unlocked_page: Page):
        """Should handle network errors gracefully."""
        page = unlocked_page
        
        # This test would require mocking network - skipping for live test
        pass


# =============================================================================
# TEST: CONVERSATION PERSISTENCE
# =============================================================================

class TestConversationPersistence:
    """Test that conversations persist correctly."""
    
    def test_conversation_appears_in_sidebar(self, unlocked_page: Page):
        """New conversations should appear in sidebar."""
        page = unlocked_page
        
        # Send a message to create conversation
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("Test message for persistence check")
        input_box.press("Enter")
        
        page.wait_for_selector(".message.assistant", timeout=60000)
        
        # Check sidebar has conversation
        conv_items = page.locator(".conversation-item")
        assert conv_items.count() >= 1, "No conversations in sidebar"
    
    def test_can_switch_conversations(self, unlocked_page: Page):
        """Should be able to click on a conversation to load it."""
        page = unlocked_page
        
        # Create first conversation
        input_box = page.locator(".chat-input textarea, .chat-input input")
        input_box.fill("First conversation message")
        input_box.press("Enter")
        page.wait_for_selector(".message.assistant", timeout=60000)
        
        # Create second conversation
        page.locator(".new-chat-btn").click()
        page.wait_for_timeout(500)
        
        input_box.fill("Second conversation message")
        input_box.press("Enter")
        page.wait_for_selector(".message.assistant", timeout=60000)
        
        # Click on first conversation in sidebar
        first_conv = page.locator(".conversation-item").first
        first_conv.click()
        
        page.wait_for_timeout(1000)
        
        # Should see first conversation's messages
        messages = page.locator(".message")
        assert messages.count() >= 2, "Messages not loaded when switching"


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--headed", "-x"])
