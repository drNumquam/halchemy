from google import genai
from concurrent.futures import ThreadPoolExecutor, TimeoutError

GEMINI_API_KEY = "AQ.Ab8RN6Ih8-1hKmtT_lU7UVGIGWFBfj8W00aoxrZXnbCwiDM3cQ"

GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
GRAY   = "\033[90m"
RESET  = "\033[0m"

client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options={
        "timeout": 10_000,  # ms
    },
)

for model in client.models.list():

    model_name = model.name

    try:

        with ThreadPoolExecutor(max_workers=1) as executor:

            future = executor.submit(
                client.models.generate_content,
                model=model_name,
                contents="Reply only OK"
            )

            resp = future.result(timeout=5)

        status = "DISPONIBILE"

    except TimeoutError:
        status = "TIMEOUT"

    except Exception as ex:

        msg = str(ex)

        if "503" in msg:
            status = "SATURO"
        else:
            status = "NON DISPONIBILE"

    if status == "DISPONIBILE":
        color = GREEN
    elif status == "SATURO":
        color = YELLOW
    elif status == "TIMEOUT":
        color = GRAY
    else:
        color = RED

    print(
        f"{model_name:<50} -> "
        f"{color}{status}{RESET}"
    )
