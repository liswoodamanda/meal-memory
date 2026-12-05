"""Meal Memory personal application.

AI attribution: Drafted with assistance from OpenAI ChatGPT.
"""

import hashlib
import io
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from src.inference import FoodRecognizer
from src.retrieval import RecipeSearcher, recipe_url
from src.storage import MealStore


PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Meal Memory",
    page_icon="🍽️",
    layout="centered",
)

torch.set_num_threads(2)


@st.cache_resource
def load_models():
    """Load saved models once per app process."""
    return (
        FoodRecognizer(PROJECT_ROOT, device="cpu"),
        RecipeSearcher(PROJECT_ROOT, device="cpu"),
    )


def show_recipe(recipe):
    """Display retrieved or saved recipe details."""
    st.write(recipe.get("title", "Recipe"))

        # Dataset URLs may be outdated. Only display user-added links.
    if recipe.get("title") == "My recipe link":
        link = recipe_url(recipe.get("source_url", ""))
        if link:
            st.link_button("Open my recipe", link)

    ingredients = recipe.get("ingredients", [])
    directions = recipe.get("directions", [])

    if ingredients:
        st.text("Ingredients\n" + "\n".join(
            f"• {item}" for item in ingredients
        ))

    if directions:
        st.text("Directions\n" + "\n".join(
            f"{index}. {step}"
            for index, step in enumerate(directions, start=1)
        ))


store = MealStore(PROJECT_ROOT / "storage")


st.markdown(
    """
    <style>
    .mm-hero {
        background: linear-gradient(120deg, #F1DED5 0%, #F4E8DE 55%, #E9E5D8 100%);
        border: 1px solid #DDC9BD;
        border-radius: 26px;
        padding: clamp(24px, 5vw, 46px);
        margin: 8px 0 30px;
        box-shadow: 0 12px 35px rgba(71, 42, 49, 0.05);
    }
    .mm-eyebrow {
        color: #743C57;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.17em;
        text-transform: uppercase;
        margin-bottom: 14px;
    }
    .mm-brand {
        color: #492A38;
        font-family: Georgia, serif;
        font-size: clamp(2.8rem, 7vw, 4.5rem);
        font-weight: 400;
        line-height: 1.05;
        letter-spacing: -0.055em;
        margin-bottom: 18px;
    }
    .mm-tagline {
        color: #493C40;
        font-size: 1.18rem;
        line-height: 1.55;
        max-width: 540px;
        margin: 0 0 12px;
    }
    .mm-description {
        color: #67575E;
        font-size: 0.96rem;
        line-height: 1.65;
        max-width: 540px;
        margin: 0;
    }
    .mm-steps {
        display: flex;
        flex-wrap: wrap;
        gap: 9px;
        margin-top: 26px;
    }
    .mm-step {
        color: #60374B;
        background: rgba(255, 255, 255, 0.62);
        border: 1px solid rgba(116, 60, 87, 0.15);
        border-radius: 999px;
        padding: 7px 13px;
        font-size: 0.8rem;
    }
    </style>

    <div class="mm-hero">
        <div class="mm-eyebrow">Your personal food journal</div>
        <div class="mm-brand">Meal Memory</div>
        <p class="mm-tagline">
            A meal worth remembering.<br>
            A recipe worth making again.
        </p>
        <p class="mm-description">
            Turn your food photos into a collection of dishes,
            recipes, and little notes for next time.
        </p>
        <div class="mm-steps">
            <span class="mm-step">01 · Capture a meal</span>
            <span class="mm-step">02 · Find a recipe</span>
            <span class="mm-step">03 · Keep the memory</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Your recipe journal")
st.sidebar.caption(
    "Save the dishes you love and the details you want to remember. "
    "Your collection is stored on this computer."
)

page = st.sidebar.radio(
    "Navigate",
    ["Add a meal", "My meals"],
)

if page == "Add a meal":
    st.subheader("1. Upload a meal photo")
    uploaded = st.file_uploader(
        "Choose a JPEG or PNG photo",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is not None:
        image_bytes = uploaded.getvalue()

        if len(image_bytes) > 10 * 1024 * 1024:
            st.error("Please choose an image smaller than 10 MB.")
            st.stop()

        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                if opened.width * opened.height > 25_000_000:
                    st.error("Please choose an image under 25 megapixels.")
                    st.stop()
                opened.load()
                photo = opened.copy()
        except (UnidentifiedImageError, OSError,
                Image.DecompressionBombError):
            st.error("This image could not be opened. Try another JPEG or PNG.")
            st.stop()

        photo_id = hashlib.sha256(image_bytes).hexdigest()
        st.image(photo, caption="Your meal", width=450)

        with st.spinner("Loading food recognition and recipe search…"):
            recognizer, searcher = load_models()

        cached_prediction = st.session_state.get("prediction")
        if (
            cached_prediction is None
            or cached_prediction["photo_id"] != photo_id
        ):
            with st.spinner("Recognizing the dish…"):
                st.session_state["prediction"] = {
                    "photo_id": photo_id,
                    "result": recognizer.predict(photo),
                }
            st.session_state.pop("meal_draft", None)

        prediction = st.session_state["prediction"]["result"]
        suggestions = prediction["suggestions"]

        st.subheader("2. Confirm the dish")
        st.caption(
            "Recognition supports 20 dish categories. Other foods can "
            "receive confident but incorrect suggestions."
        )

        for suggestion in suggestions:
            st.write(
                f"{suggestion['display_name'].title()} — "
                f"model score {suggestion['score']:.1%}"
            )

        if prediction["needs_review"]:
            st.warning(
                "The model is uncertain. Please check the suggestions "
                "or enter the dish yourself."
            )

        options = [
            "Choose a suggestion…",
            *[item["display_name"] for item in suggestions],
            "None of these — enter another dish",
        ]

        with st.form(f"confirm_{photo_id}"):
            choice = st.selectbox("Dish suggestion", options)
            custom_dish = st.text_input(
                "Or enter/correct the dish name",
                max_chars=150,
            )
            preferences = st.text_input(
                "Optional recipe preferences",
                placeholder="For example: with mushrooms",
                max_chars=300,
            )
            confirm = st.form_submit_button(
                "Confirm dish and find recipes",
                type="primary",
            )

        if confirm:
            if custom_dish.strip():
                confirmed_dish = custom_dish.strip()
            elif choice not in {
                options[0],
                "None of these — enter another dish",
            }:
                confirmed_dish = choice
            else:
                st.error("Choose a dish or enter its name.")
                st.stop()

            with st.spinner("Finding related recipes…"):
                recipes = searcher.search(
                    confirmed_dish,
                    preferences=preferences,
                    top_k=5,
                )

            st.session_state["meal_draft"] = {
                "photo_id": photo_id,
                "dish": confirmed_dish,
                "recipes": recipes,
                "saved_id": None,
            }

        draft = st.session_state.get("meal_draft")

        if draft and draft["photo_id"] == photo_id:
            st.subheader("3. Choose a recipe and save")
            st.write("Confirmed dish:", draft["dish"])
            st.caption(
                "These are related recipes, not the exact recipe recovered "
                "from your photo. Preferences influence ranking but are "
                "not guaranteed. Source recipes may contain errors or old links."
            )

            for index, recipe in enumerate(draft["recipes"], start=1):
                with st.expander(f"{index}. {recipe['title']}"):
                    show_recipe(recipe)

            with st.form(f"save_{photo_id}"):
                recipe_choice = st.selectbox(
                    "Recipe to attach",
                    options=[-1, -2, *range(len(draft["recipes"]))],
                    format_func=lambda value: (
                        "Save without a recipe" if value == -1 else
                        "Attach my own recipe link" if value == -2 else
                        f"{value + 1}. {draft['recipes'][value]['title']}"
                    ),
                )
                own_link = st.text_input(
                    "Your recipe URL, if attaching your own",
                    max_chars=2000,
                )
                notes = st.text_area(
                    "Personal notes",
                    placeholder="What would you change next time?",
                    max_chars=5000,
                )
                save = st.form_submit_button(
                    "Save meal",
                    type="primary",
                    disabled=draft["saved_id"] is not None,
                )

            if save:
                selected_recipe = None

                if recipe_choice == -2:
                    link = recipe_url(own_link)
                    if not link:
                        st.error("Enter a valid HTTP or HTTPS recipe URL.")
                        st.stop()
                    selected_recipe = {
                        "title": "My recipe link",
                        "source_url": link,
                    }
                elif recipe_choice >= 0:
                    selected_recipe = draft["recipes"][recipe_choice]

                draft["saved_id"] = store.save(
                    image=photo,
                    dish=draft["dish"],
                    notes=notes,
                    recipe=selected_recipe,
                )
                st.rerun()

            if draft["saved_id"]:
                st.success("Meal saved. Open My meals to find it again.")

else:
    st.subheader("Your saved meals")
    query = st.text_input(
        "Search dishes, notes, or recipe titles",
        max_chars=300,
    )
    meals = store.list_meals(query)

    if not meals:
        st.info("No matching meals yet. Add a meal to start your collection.")
    else:
        st.write(f"{len(meals)} saved meal(s)")
        for item in meals:
            with st.expander(
                f"{item['dish']} · {item['created_at'][:10]}"
            ):
                meal = store.get(item["id"])
                st.image(meal["image_jpeg"], width=450)

                if meal["notes"]:
                    st.text(meal["notes"])

                if meal["recipe"]:
                    show_recipe(meal["recipe"])
                else:
                    st.caption("No recipe attached.")

    st.divider()
    st.caption(
        "Saved meals survive app restarts while the storage directory "
        "is retained. Download a personal backup before moving the app."
    )
    st.download_button(
        "Download my meal collection",
        data=store.export_database(),
        file_name="meal_memory_backup.sqlite3",
        mime="application/vnd.sqlite3",
    )
