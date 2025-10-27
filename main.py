# Imports
import asyncio
import logging
import re
import signal
import sys
import traceback
import json
import time
from typing import Optional, List, Dict
import ollama

from telegram import Update, MessageOriginUser, ReactionTypeEmoji
from telegram.constants import ChatAction
from telegram.constants import ParseMode
from telegram.error import BadRequest, Forbidden
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters, CallbackContext
# noinspection PyProtectedMember
from telegram.ext._utils.types import HandlerCallback, CCT, RT
from telegram.helpers import mention_html

from secrets import token, devIds
from utils import generate_long_string, escape

# Set up logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO
)
logger = logging.getLogger(__name__)

# Variables
messages = []
exiting = False
should_stop = False
CommandCallback = HandlerCallback[Update, CCT, RT]
handlers: dict[str, CommandCallback] = {}
FORWARD_WAIT = "forward_wait"
ai_mode_chats = set()  # Set of chat IDs where AI mode is active
OLLAMA_HOST = "http://192.168.1.10:11434"  # Ollama server URL

# Message history tracking
chat_histories = {}  # {chat_id: [{"user": str, "message": str, "timestamp": float}]}
MAX_HISTORY_LENGTH = 10  # Keep last 10 messages per chat


# Utilities
def generate_messages(count: int):
    messages.clear()
    for _ in range(count):
        messages.append(generate_long_string())

def add_handler(command_name: str, function: CommandCallback):
    app.add_handler(CommandHandler(command_name, function))
    handlers[command_name] = function

# History management functions
def add_message_to_history(chat_id: int, user_name: str, message_text: str):
    """Add a message to chat history"""
    if chat_id not in chat_histories:
        chat_histories[chat_id] = []
    
    chat_histories[chat_id].append({
        "user": user_name,
        "message": message_text,
        "timestamp": time.time()
    })
    
    # Keep only the last MAX_HISTORY_LENGTH messages
    if len(chat_histories[chat_id]) > MAX_HISTORY_LENGTH:
        chat_histories[chat_id] = chat_histories[chat_id][-MAX_HISTORY_LENGTH:]

def get_chat_history(chat_id: int) -> List[Dict]:
    """Get chat history for a specific chat"""
    return chat_histories.get(chat_id, [])

def format_chat_history(chat_id: int) -> str:
    """Format chat history as a readable string for AI"""
    history = get_chat_history(chat_id)
    if not history:
        return "No previous messages in this chat."
    
    formatted = "Recent chat history:\n"
    for msg in history[-5:]:  # Only show last 5 messages to avoid token limits
        user = msg["user"]
        text = msg["message"]
        formatted += f"- {user}: {text}\n"
    
    return formatted

# AI Functions
async def call_ollama(prompt: str, model: str = "gemma3:4b") -> str:
    """Call Ollama API to get AI response using the official library"""
    try:
        # Configure Ollama client
        client = ollama.Client(host=OLLAMA_HOST)
        
        # Generate response
        response = client.generate(
            model=model,
            prompt=prompt,
            stream=False,
            options={
                'temperature': 0.7,
                'top_p': 0.9,
                'max_tokens': 150  # Limit response length for chat
            }
        )
        
        response_text = response.get('response', "Sorry, I couldn't generate a response.")
        logger.info(f"🤖 AI Response [{model}]: {response_text}")
        return response_text
    except Exception as e:
        logger.error(f"Ollama API error: {e}")
        return "Sorry, I'm having trouble connecting to my AI brain right now."

async def should_react_to_message(message_text: str) -> tuple[bool, str]:
    """Use AI to determine if bot should react and what reaction to use"""
    prompt = f"""You are analyzing a message to decide if a bot should react and what reaction to use.

Message: "{message_text}"

Available reactions: 👍 👎 😂 ❤️ 😮 😢 🤔 🎉 😴

Rules:
- Only react if the message clearly warrants it
- Don't react to every message
- Use 👍 for positive/good things
- Use 👎 for negative/bad things  
- Use 😂 for funny/jokes
- Use ❤️ for love/affection
- Use 😮 for surprise/shock
- Use 😢 for sadness
- Use 🤔 for thinking/contemplation
- Use 🎉 for celebration/excitement
- Use 😴 for boring/sleepy content

Respond with ONLY the emoji if you should react, or "NO" if no reaction needed.

Response:"""

    try:
        response = await call_ollama(prompt)
        response = response.strip()
        
        # Check if response is a valid emoji (removed ❓ as it causes issues)
        valid_emojis = ["👍", "👎", "😂", "❤️", "😮", "😢", "🤔", "🎉", "😴"]
        if response in valid_emojis:
            logger.info(f"😊 AI Reaction Decision: {response} for message: '{message_text[:50]}...'")
            return True, response
        else:
            logger.info(f"🚫 AI Reaction Decision: No reaction for message: '{message_text[:50]}...'")
            return False, ""
    except Exception as e:
        logger.error(f"Error in AI reaction decision: {e}")
        return False, ""

async def should_respond_to_message(message_text: str, chat_context: str = "", chat_history: str = "") -> bool:
    """Use AI to decide if bot should respond to a message"""
    prompt = f"""You are a Telegram bot deciding whether to respond to a message.

Message: "{message_text}"
Chat context: {chat_context}

{chat_history}

Consider:
- Is this a direct question or request that needs an answer?
- Is the message interesting or engaging?
- Would a response add value to the conversation?
- Is the message directed at the bot or the group in general?
- Should you respond to spam, commands, or off-topic messages?
- Does the message reference something from the chat history that needs clarification?

Rules:
- Respond to genuine questions and requests
- Respond to interesting topics and discussions
- Respond if the message seems to reference past events you should know about
- Don't respond to spam, random gibberish, or obvious bot messages
- Don't respond to every single message
- Be selective and thoughtful about when to engage

Respond with ONLY "YES" if you should respond, or "NO" if you should not respond.

Response:"""

    try:
        response = await call_ollama(prompt)
        response = response.strip().upper()
        should_respond = response == "YES"
        
        decision = "✅ RESPOND" if should_respond else "❌ DON'T RESPOND"
        logger.info(f"🤔 AI Response Decision: {decision} for message: '{message_text[:50]}...'")
        
        return should_respond
    except Exception as e:
        logger.error(f"Error in AI response decision: {e}")
        # Fallback to random probability if AI fails
        import random
        fallback = random.random() < 0.2
        logger.warning(f"🔄 Using fallback decision: {'RESPOND' if fallback else 'DON\'T RESPOND'}")
        return fallback


# Bot commands
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    print("/start called")
    await update.effective_message.reply_markdown_v2(
        """
Я *Spam Bot*\\!

Добавьте меня в канал или группу, а потом используйте одну из команд, чтобы начать атаку\\.
Используйте /help\\.
        """
    )

async def help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_markdown_v2(
"""
*Мои команды*

`/start` \\- запустить бота *\\(только в ЛС\\)*
`/hack` \\- начать атаку *\\(в нужном чате\\)*
`/attack <chat>` \\- атаковать чат по @username или Chat ID
`/delete` \\- удалить все сообщения, связанные с атакой
`/stop` \\- остановить атаку
`/ai` \\- включить/выключить AI режим для чата
`/chatid` \\- получить ID текущего чата
`/help` \\- помощь
`/userid` \\- получить ID пользователя по пересланному сообщению
`/me` \\- Имя бота
`/creator` \\- Создатель бота
`/rights` \\- получить права бота в указанной группе или канале
`/editname` \\- изменить название группы или канала
`/editdesc` \\- изменить описание группы или канала
`/editpfp` \\- изменить фото профиля группы или канала
"""
    )

async def hack(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global should_stop

    generate_messages(10)
    for message in messages:
        def ignore_interrupt(_, __):
            global exiting
            exiting = True
            print("Interrupt received, exiting...")

        signal.signal(signal.SIGINT, ignore_interrupt)
        with open("messages.txt", "a") as file:
            sent_message = await update.effective_message.reply_text(f"{message}512")
            file.write(f"{sent_message.chat_id} {sent_message.message_id}\n")
        # noinspection PyUnboundLocalVariable
        if exiting: sys.exit()
        if should_stop:
            should_stop = False
            break
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        await asyncio.sleep(1)  # Задержка между сообщениями в 2 секунды

async def attack(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global should_stop

    arguments = update.effective_message.text.split(" ")
    chat_id = "-1"
    msgs = 10
    try:
        chat_id = arguments[1]
        try:
            msgs = int(arguments[2])
        except IndexError: pass
    except IndexError:
        await update.effective_message.reply_markdown_v2("*Пожалуйста, укажите ID чата как аргумент к этой команде\\.*")
        return

    await update.effective_message.reply_markdown_v2("*_Начинаю атаку\\.\\.\\._*")

    generate_messages(msgs)
    for message in messages:
        def ignore_interrupt(_, __):
            global exiting
            exiting = True
            print("Interrupt received, exiting...")

        signal.signal(signal.SIGINT, ignore_interrupt)
        with open("messages.txt", "a") as file:
            try:
                sent_message = await (await update.get_bot().get_chat(chat_id)).send_message(
                    f"{message}512", parse_mode=ParseMode.MARKDOWN_V2
                )
                file.write(f"{sent_message.chat_id} {sent_message.message_id}\n")
            except Forbidden as e:
                print(e)
                try:
                    sent_message = await update.get_bot().send_message(
                        chat_id=chat_id,
                        text=f"{message}512", parse_mode=ParseMode.MARKDOWN_V2
                    )
                    file.write(f"{sent_message.chat_id} {sent_message.message_id}\n")
                except Forbidden:
                    await update.effective_message.reply_markdown_v2(
                        "*Я не в этой группе или канале, пожалуйста, добавьте меня, чтобы продолжить\\!*"
                    )
                    return
        # noinspection PyUnboundLocalVariable
        if exiting: sys.exit()
        if should_stop:
            should_stop = False
            break
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        await asyncio.sleep(1)  # Задержка между сообщениями в 2 секунды

    await update.effective_message.reply_markdown_v2("*_Атака завершена\\!_*")

async def delete(update: Update, context: ContextTypes.DEFAULT_TYPE):
    arguments = update.effective_message.text.split(" ")
    all = False
    msg_chat_id = update.effective_message.chat_id
    if len(arguments) > 1:
        if arguments[1].lower() == "all":
            all = True
        elif re.search(r"^-?\d+$", arguments[1]):
            msg_chat_id = int(arguments[1])

    deleted = 0
    remaining = []
    with open("messages.txt", "r") as file:
        last_id = -1
        for msg in file.readlines():
            try:
                chat_id = int(msg.split(" ")[0])
                if chat_id == msg_chat_id or all:
                    message_id = int(msg.split(" ")[1])
                    await update.get_bot().delete_message(chat_id=chat_id, message_id=message_id)
                    deleted += 1
                    last_id = message_id
                else:
                    remaining.append(msg)
            except BadRequest as e:
                await update.effective_message.reply_markdown_v2(f"Ошибка при удалении сообщения: {e.message}")
                remaining.append(msg)
                pass
    with open("messages.txt", "w") as file:
        file.writelines(remaining)
    await update.effective_message.reply_markdown_v2(f"*{deleted} сообщений было успешно удалено\\!*")

async def stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global should_stop
    should_stop = True
    await update.effective_message.reply_markdown_v2(f"*Останавливаюсь\\!*")

async def chatid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_markdown_v2(f"{update.effective_message.chat_id}".replace("-", "\\-"))

async def debug(update: Update, context: ContextTypes.DEFAULT_TYPE):
    raise ZeroDivisionError()

async def userid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Устанавливаем состояние ожидания пересланного сообщения
    context.user_data['state'] = FORWARD_WAIT
    await update.message.reply_text("Пожалуйста, перешлите сообщение от нужного пользователя для получения его ID")

async def me(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_markdown_v2("Я @SPAM145226721BOT")

async def creator(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_markdown_v2(
        "Меня создал @denis0001\\_dev, программист, который знает большинство популярных языков программирования\\!"
    )

async def send(update: Update, context: ContextTypes.DEFAULT_TYPE):
    arguments = update.effective_message.text.split(" ")
    if len(arguments) < 2:
        await update.effective_message.reply_markdown_v2("*Пожалуйста, укажите ID чата как аргумент к этой команде\\.*")
        return

    chat_id = arguments[1]
    msgs = 1
    message = None
    if len(arguments) > 2:
        try:
            msgs = int(arguments[2])
            message = " ".join(arguments[3:])
        except ValueError as e:
            print(e)

    if message:
        await context.bot.send_message(chat_id=chat_id, text=message)
        await update.effective_message.reply_text("Сообщение отправлено!")
        return
    context.user_data['send_mode'] = True
    context.user_data['send_target_chat_id'] = chat_id
    context.user_data['send_count'] = msgs

    await update.effective_message.reply_text("Пожалуйста, отправьте сообщение, которое вы хотите переслать/отправить.")

async def rights(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = update.effective_message.text.split()
    if len(args) < 2:
        await update.effective_message.reply_text(
            "Пожалуйста, укажите ID или @username группы/канала как аргумент к этой команде.\nПример: /rights -1001234567890"
        )
        return
    chat_id = args[1]
    bot_id = context.bot.id
    try:
        member = await context.bot.get_chat_member(chat_id, bot_id)
        status = member.status
        rights = []
        if hasattr(member, 'can_change_info') and member.can_change_info:
            rights.append('can_change_info')
        if hasattr(member, 'can_post_messages') and member.can_post_messages:
            rights.append('can_post_messages')
        if hasattr(member, 'can_edit_messages') and member.can_edit_messages:
            rights.append('can_edit_messages')
        if hasattr(member, 'can_delete_messages') and member.can_delete_messages:
            rights.append('can_delete_messages')
        if hasattr(member, 'can_invite_users') and member.can_invite_users:
            rights.append('can_invite_users')
        if hasattr(member, 'can_restrict_members') and member.can_restrict_members:
            rights.append('can_restrict_members')
        if hasattr(member, 'can_pin_messages') and member.can_pin_messages:
            rights.append('can_pin_messages')
        if hasattr(member, 'can_promote_members') and member.can_promote_members:
            rights.append('can_promote_members')
        if hasattr(member, 'can_manage_chat') and member.can_manage_chat:
            rights.append('can_manage_chat')
        if hasattr(member, 'can_manage_video_chats') and member.can_manage_video_chats:
            rights.append('can_manage_video_chats')
        if hasattr(member, 'can_manage_topics') and member.can_manage_topics:
            rights.append('can_manage_topics')
        if hasattr(member, 'can_post_stories') and member.can_post_stories:
            rights.append('can_post_stories')
        if hasattr(member, 'can_edit_stories') and member.can_edit_stories:
            rights.append('can_edit_stories')
        if hasattr(member, 'can_delete_stories') and member.can_delete_stories:
            rights.append('can_delete_stories')
        rights_text = '\n'.join(rights) if rights else 'Нет специальных прав.'
        await update.effective_message.reply_text(
            f"Статус бота в чате: {status}\nПрава:\n{rights_text}"
        )
    except Forbidden:
        await update.effective_message.reply_text(
            "У меня нет доступа к этому чату или меня там нет."
        )
    except BadRequest as e:
        await update.effective_message.reply_text(
            f"Ошибка: {e.message}"
        )
    except Exception as e:
        await update.effective_message.reply_text(
            f"Произошла неизвестная ошибка: {e}"
        )

async def editname(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = update.effective_message.text.split()
    if len(args) < 3:
        await update.effective_message.reply_text(
            "Пожалуйста, укажите ID или @username группы/канала и новое имя.\nПример: /editname -1001234567890 НовоеИмя"
        )
        return
    chat_id = args[1]
    new_title = " ".join(args[2:])
    try:
        await context.bot.set_chat_title(chat_id, new_title)
        await update.effective_message.reply_text(f"Название чата {chat_id} изменено на: {new_title}")
    except Forbidden:
        await update.effective_message.reply_text("У меня нет прав для изменения названия этого чата.")
    except BadRequest as e:
        await update.effective_message.reply_text(f"Ошибка: {e.message}")
    except Exception as e:
        await update.effective_message.reply_text(f"Произошла неизвестная ошибка: {e}")

async def editdesc(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = update.effective_message.text.split()
    if len(args) < 3:
        await update.effective_message.reply_text(
            "Пожалуйста, укажите ID или @username группы/канала и новое описание.\nПример: /editdesc -1001234567890 Новое описание группы"
        )
        return
    chat_id = args[1]
    new_desc = " ".join(args[2:])
    try:
        await context.bot.set_chat_description(chat_id, new_desc)
        await update.effective_message.reply_text(f"Описание чата {chat_id} изменено на: {new_desc}")
    except Forbidden:
        await update.effective_message.reply_text("У меня нет прав для изменения описания этого чата.")
    except BadRequest as e:
        await update.effective_message.reply_text(f"Ошибка: {e.message}")
    except Exception as e:
        await update.effective_message.reply_text(f"Произошла неизвестная ошибка: {e}")

async def editpfp(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = update.effective_message.text.split()
    if len(args) < 2:
        await update.effective_message.reply_text(
            "Пожалуйста, укажите ID или @username группы/канала как аргумент к этой команде.\nПример: /editpfp -1001234567890 (в ответ на фото)"
        )
        return
    chat_id = args[1]
    # Check if the message is a reply to a photo
    if not update.message.reply_to_message or not update.message.reply_to_message.photo:
        await update.effective_message.reply_text(
            "Пожалуйста, используйте эту команду в ответ на сообщение с фотографией."
        )
        return
    # Get the largest photo size
    photo = update.message.reply_to_message.photo[-1]
    try:
        file = await context.bot.get_file(photo.file_id)
        file_path = f"/tmp/{photo.file_id}.jpg"
        await file.download_to_drive(file_path)
        with open(file_path, "rb") as img:
            await context.bot.set_chat_photo(chat_id, img)
        await update.effective_message.reply_text(f"Фото профиля чата {chat_id} успешно изменено!")
    except Forbidden:
        await update.effective_message.reply_text("У меня нет прав для изменения фото этого чата.")
    except BadRequest as e:
        await update.effective_message.reply_text(f"Ошибка: {e.message}")
    except Exception as e:
        await update.effective_message.reply_text(f"Произошла неизвестная ошибка: {e}")

async def ai(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Toggle AI mode for the current chat"""
    chat_id = update.effective_chat.id
    chat_title = update.effective_chat.title or f"Chat {chat_id}"
    
    if chat_id in ai_mode_chats:
        ai_mode_chats.remove(chat_id)
        logger.info(f"🔴 AI Mode DISABLED for chat: {chat_title} ({chat_id})")
        await update.effective_message.reply_markdown_v2("*AI режим отключен для этого чата\\.*")
    else:
        ai_mode_chats.add(chat_id)
        logger.info(f"🟢 AI Mode ENABLED for chat: {chat_title} ({chat_id})")
        await update.effective_message.reply_markdown_v2("*AI режим включен для этого чата\\. Теперь я буду отвечать на сообщения с помощью ИИ\\!*")

# Handlers
async def error(obj: object, context: CallbackContext):
    print(obj)

    update: Optional[Update] = None

    if obj is Update or isinstance(obj, Update):
        # noinspection PyTypeChecker
        update = obj

    if update and update.effective_message:
        await update.effective_message.reply_markdown_v2(
            "Sorry, there was an error\\. Please try again or contact @denis0001\\_dev for support\\."
        )

    print(sys.exc_info()[0].__name__)

    trace = escape("".join(traceback.format_tb(sys.exc_info()[2])))
    payload = []
    user_id_str = ""
    if update and update.effective_user:
        bad_user = mention_html(update.effective_user.id, update.effective_user.first_name)
        payload.append(f' с пользователем {bad_user}')
        user_id_str = f"\nUser ID: <code>{update.effective_user.id}</code>"
    if update and update.effective_chat:
        payload.append(f' внутри чата <i>{update.effective_chat.title}</i>')
        if update.effective_chat.username:
            payload.append(f' (@{update.effective_chat.username})')
    if update and update.poll:
        payload.append(f' с id опроса {update.poll.id}.')
    text = f"Ошибка <code>{sys.exc_info()[0].__name__}</code> случилась{''.join(payload)}.{user_id_str} " \
           f"Полная трассировка:\n\n<code>{trace}</code>"
    print(text)
    for dev_id in devIds:
        await context.bot.send_message(dev_id, text, parse_mode=ParseMode.HTML)
    raise

async def handle_ai_message(update: Update, context: CallbackContext):
    """Handle messages when AI mode is active"""
    chat_id = update.effective_chat.id
    
    # Skip if AI mode is not active for this chat
    if chat_id not in ai_mode_chats:
        return
    
    # Skip bot messages
    if update.effective_user.is_bot:
        return
    
    # Skip commands
    if update.effective_message.text and update.effective_message.text.startswith('/'):
        return
    
    message_text = update.effective_message.text or ""
    
    # Skip empty messages
    if not message_text.strip():
        return
    
    # Add message to history
    user_name = update.effective_user.first_name or "Unknown"
    add_message_to_history(chat_id, user_name, message_text)
    
    # Log incoming message
    chat_title = update.effective_chat.title or "Private Chat"
    logger.info(f"📨 Message from {user_name} in {chat_title}: '{message_text[:100]}...'")
    
    # Get chat context and history for better decision making
    chat_context = f"Chat: {update.effective_chat.title or 'Private Chat'}"
    chat_history = format_chat_history(chat_id)
    
    # Use AI to decide whether to respond (with history context)
    should_respond = await should_respond_to_message(message_text, chat_context, chat_history)
    
    if should_respond:
        # Show typing indicator
        try:
            await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
        except Exception as e:
            logger.error(f"Error sending typing indicator: {e}")
        
        # Create prompt for AI response with full context
        prompt = f"""You are a helpful and friendly Telegram bot assistant. Respond to this message in a natural, conversational way.

Current message: "{message_text}"
Chat context: {chat_context}

{chat_history}

Guidelines:
- Keep responses concise (under 100 words)
- Be helpful and engaging
- Match the tone of the conversation
- Use chat history to provide relevant context when appropriate
- If the message references something from the history, acknowledge it
- Respond in the same language as the message, or English if unsure
- Don't be overly formal or robotic
- Add personality but stay appropriate
- Don't write the message in multiple languages in one message

Your response:"""
        
        # Get AI response
        ai_response = await call_ollama(prompt)
        
        # Add bot response to history
        add_message_to_history(chat_id, "Bot", ai_response)
        
        # Send response
        try:
            await update.effective_message.reply_text(ai_response)
        except Exception as e:
            logger.error(f"Error sending AI response: {e}")
    
    # Use AI to decide if we should react
    should_react, reaction_emoji = await should_react_to_message(message_text)
    if should_react:
        try:
            # Validate emoji before sending
            valid_emojis = ["👍", "👎", "😂", "❤️", "😮", "😢", "🤔", "🎉", "😴"]
            if reaction_emoji in valid_emojis:
                await context.bot.set_message_reaction(
                    chat_id=chat_id,
                    message_id=update.effective_message.message_id,
                    reaction=[ReactionTypeEmoji(reaction_emoji)]
                )
                logger.info(f"✅ Reaction sent: {reaction_emoji}")
            else:
                logger.warning(f"⚠️ Invalid emoji for reaction: {reaction_emoji}")
        except Exception as e:
            logger.error(f"❌ Error setting reaction {reaction_emoji}: {e}")

async def handle_forward(update: Update, context: CallbackContext):
    print("handler fired")
    # Проверяем, находится ли пользователь в состоянии ожидания
    if update.effective_message.forward_origin:
        print(context.user_data.get('state'))
        if context.user_data.get('state') == FORWARD_WAIT:
            print(update.message.forward_origin)
            orig: MessageOriginUser | None = update.message.forward_origin
            # Проверяем, что сообщение пересланное
            if orig:
                # Получаем ID оригинального отправителя
                user_id = orig.sender_user.id
                username = orig.sender_user.username

                # Формируем ответное сообщение
                response = f"ID пользователя: {user_id}\n"
                if username:
                    response += f"Имя пользователя: {username}"

                # Отправляем ответ
                await update.message.reply_text(response)
                # Очищаем состояние
                context.user_data.pop('state', None)
            else:
                await update.message.reply_text("Пожалуйста, перешлите именно сообщение от нужного пользователя")
    elif context.user_data.get('send_mode'):
        print("Send mode")
        chat_id = context.user_data.get('send_target_chat_id')
        msgs = context.user_data.get('send_count', 1)
        message = update.effective_message
        print(f"Sending to {chat_id} {msgs} times: {message.text}")

        if not update.effective_user.is_bot:
            for _ in range(msgs):
                if message.text:
                    await context.bot.send_message(chat_id=chat_id, text=message.text)
                elif message.photo:
                    await context.bot.send_photo(chat_id=chat_id, photo=message.photo[-1].file_id, caption=message.caption)
                elif message.document:
                    await context.bot.send_document(chat_id=chat_id, document=message.document.file_id,
                                                    caption=message.caption)
                elif message.sticker:
                    await context.bot.send_sticker(chat_id=chat_id, sticker=message.sticker.file_id)
                elif message.voice:
                    await context.bot.send_voice(chat_id=chat_id, voice=message.voice.file_id, caption=message.caption)
                elif message.audio:
                    await context.bot.send_audio(chat_id=chat_id, audio=message.audio.file_id, caption=message.caption)
                elif message.video:
                    await context.bot.send_video(chat_id=chat_id, video=message.video.file_id, caption=message.caption)
                else:
                    await update.effective_message.reply_text("Тип сообщения не поддерживается.")
                    context.user_data['send_mode'] = False
                    return

            await update.effective_message.reply_text("Сообщение отправлено.")
            context.user_data['send_mode'] = False


async def process_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    for i, cmd in enumerate(handlers):
        if update.effective_message.text.lower().startswith(f"/{cmd.lower()}"):
            await handlers[cmd](update, context)

async def admin(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = update.effective_message.text.split()
    if len(args) < 2:
        await update.effective_message.reply_text(
            "Пожалуйста, укажите ID или @username группы/канала как аргумент к этой команде.\nПример: /admin -1001234567890"
        )
        return
    chat_id = args[1]
    user_id = update.effective_user.id
    try:
        # Try to promote the user to admin with basic rights
        await context.bot.promote_chat_member(
            chat_id=chat_id,
            user_id=user_id,
            can_change_info=True,
            can_post_messages=True,
            can_edit_messages=True,
            can_delete_messages=True,
            can_invite_users=True,
            can_restrict_members=True,
            can_pin_messages=True,
            can_promote_members=False
        )
        await update.effective_message.reply_text(
            f"Пользователь {user_id} был назначен администратором в чате {chat_id} (если у меня есть права)."
        )
    except Forbidden:
        await update.effective_message.reply_text(
            "У меня нет прав для назначения администратора в этом чате."
        )
    except BadRequest as e:
        await update.effective_message.reply_text(
            f"Ошибка: {e.message}"
        )
    except Exception as e:
        await update.effective_message.reply_text(
            f"Произошла неизвестная ошибка: {e}"
        )

# Main bot
app = ApplicationBuilder().token(token).build()

# Command handlers
add_handler("hack", hack)
add_handler("start", start)
add_handler("help", help)
add_handler("delete", delete)
add_handler("stop", stop)
add_handler("attack", attack)
add_handler("ai", ai)
add_handler("chatid", chatid)
add_handler("debug", debug)
add_handler("userid", userid)
add_handler("me", me)
add_handler("creator", creator)
add_handler("send", send)
add_handler("admin", admin)
add_handler("rights", rights)
add_handler("editname", editname)
add_handler("editdesc", editdesc)
add_handler("editpfp", editpfp)

# Misc handlers
app.add_handler(MessageHandler(filters.TEXT & filters.COMMAND, process_command))
app.add_handler(MessageHandler(~filters.StatusUpdate.ALL, handle_ai_message))
app.add_handler(MessageHandler(~filters.StatusUpdate.ALL, handle_forward))
app.add_error_handler(error)

app.run_polling()