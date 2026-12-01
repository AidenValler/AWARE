import customtkinter as ctk
import pandas as pd
import joblib
from PIL import Image
import os

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("AWARE - Civic Delay Prediction System")
try:
    try:
        window_scale = app._get_window_scaling()
    except Exception:
        window_scale = 1

    window_width = min(
        1100,
        int(app.winfo_screenwidth() / window_scale) - 60
    )

    window_height = min(
        850,
        int(app.winfo_screenheight() / window_scale) - 140
    )

    app.geometry(f"{window_width}x{window_height}")

except Exception:
    app.geometry("1100x850")

app.minsize(950, 650)


BG_COLOR = "#F7F9FC"
WHITE = "#FFFFFF"
BLUE = "#315D8C"
BLUE_LIGHT = "#EAF2FA"
BLUE_MID = "#5B82AA"
BLUE_DARK = "#24496F"
TEXT = "#1E293B"
MUTED = "#64748B"
BORDER = "#D7E1EC"
ERROR = "#B42318"


app.configure(fg_color=BG_COLOR)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_DIR = os.path.join(PROJECT_DIR, "model")
GRAPH_DIR = os.path.join(PROJECT_DIR, "Graphs")


try:
    logistic_model = joblib.load(
        os.path.join(
            MODEL_DIR,
            "prediction_logestic_regression.pkl"
        )
    )

    random_forest_model = joblib.load(
        os.path.join(
            MODEL_DIR,
            "prediction_random_forest.pkl"
        )
    )

except Exception as error:
    logistic_model = None
    random_forest_model = None

    print("Model loading error:", error)


def clear_screen():
    for widget in app.winfo_children():
        widget.destroy()


def show_error(message):
    error_label = ctk.CTkLabel(
        app,
        text=message,
        font=ctk.CTkFont(
            size=15,
            weight="bold"
        ),
        text_color=ERROR
    )

    error_label.pack(
        pady=10
    )


def predict_delay(
    model,
    category,
    subcategory,
    state,
    city,
    locality,
    issue_age
):
    if model is None:
        raise ValueError(
            "Model could not be loaded. Please check the model files."
        )

    values = [
        category,
        subcategory,
        state,
        city,
        locality,
        issue_age
    ]

    if any(
        value is None or str(value).strip() == ""
        for value in values
    ):
        raise ValueError(
            "Please select all issue details before predicting."
        )

    issue_age_mapping = {
        "today": 0,
        "1-3 days": 2,
        "4-7_days": 5,
        "1-4_weeks": 21,
        "more than 1 month": 30
    }

    if issue_age not in issue_age_mapping:
        raise ValueError("Invalid issue age selected.")

    issue_age = issue_age_mapping[issue_age]

    category_mapping = {
        "public services": "public_services"
    }

    category = category_mapping.get(
        category,
        category
    ).strip().lower()

    subcategory = subcategory.strip().lower()
    state = state.strip().lower()
    city = city.strip().lower()
    locality = locality.strip().lower()

    data = pd.DataFrame([{
        "category": category,
        "subcategory": subcategory,
        "state": state,
        "city": city,
        "mohalla / locality": locality,
        "approximate issue age": issue_age
    }])

    if hasattr(model, "feature_names_in_"):
        expected_columns = list(model.feature_names_in_)

        missing_columns = [
            column for column in expected_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                "Model input columns do not match the training data: "
                + ", ".join(missing_columns)
            )

        data = data[expected_columns]

    probability = model.predict_proba(data)[0]

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Delay class is missing from the trained model."
        )

    delay_index = classes.index(1)

    return probability[delay_index] * 100


def show_prediction(
    model,
    category,
    subcategory,
    state,
    city,
    locality,
    issue_age,
    result_label,
    message_label
):
    try:
        probability = predict_delay(
            model,
            category,
            subcategory,
            state,
            city,
            locality,
            issue_age
        )

        result_label.configure(
            text=f"{probability:.1f}%",
            text_color=BLUE_DARK
        )

        message_label.configure(
            text="Prediction generated successfully.",
            text_color=BLUE
        )

    except Exception as error:
        result_label.configure(
            text="--%",
            text_color=ERROR
        )

        message_label.configure(
            text=f"Error: {error}",
            text_color=ERROR
        )


def home_screen():
    clear_screen()

    main_frame = ctk.CTkFrame(
        app,
        fg_color=BG_COLOR
    )

    main_frame.pack(
        fill="both",
        expand=True,
        padx=50,
        pady=35
    )

    heading = ctk.CTkLabel(
        main_frame,
        text="AWARE",
        font=ctk.CTkFont(
            size=46,
            weight="bold"
        ),
        text_color=BLUE_DARK
    )

    heading.pack(
        pady=(55, 5)
    )

    subtitle = ctk.CTkLabel(
        main_frame,
        text="Civic Delay Prediction System",
        font=ctk.CTkFont(
            size=21
        ),
        text_color=MUTED
    )

    subtitle.pack(
        pady=(0, 55)
    )

    button_frame = ctk.CTkFrame(
        main_frame,
        fg_color="transparent"
    )

    button_frame.pack()

    logistic_button = ctk.CTkButton(
        button_frame,
        text="Logistic Regression",
        width=450,
        height=65,
        corner_radius=14,
        font=ctk.CTkFont(
            size=18,
            weight="bold"
        ),
        fg_color=BLUE,
        hover_color=BLUE_DARK,
        command=lambda: prediction_screen(
            "Logistic Regression",
            logistic_model
        )
    )

    logistic_button.pack(
        pady=10
    )

    random_forest_button = ctk.CTkButton(
        button_frame,
        text="Random Forest",
        width=450,
        height=65,
        corner_radius=14,
        font=ctk.CTkFont(
            size=18,
            weight="bold"
        ),
        fg_color=BLUE_MID,
        hover_color=BLUE_DARK,
        command=lambda: prediction_screen(
            "Random Forest",
            random_forest_model
        )
    )

    random_forest_button.pack(
        pady=10
    )

    graphs_button = ctk.CTkButton(
        button_frame,
        text="Graphs",
        width=450,
        height=65,
        corner_radius=14,
        fg_color=WHITE,
        hover_color=BLUE_LIGHT,
        border_width=2,
        border_color=BLUE,
        text_color=BLUE_DARK,
        font=ctk.CTkFont(
            size=18,
            weight="bold"
        ),
        command=show_graphs
    )

    graphs_button.pack(
        pady=10
    )


def prediction_screen(model_name, model):
    clear_screen()

    main_frame = ctk.CTkScrollableFrame(
        app,
        fg_color=BG_COLOR
    )

    main_frame.pack(
        fill="both",
        expand=True,
        padx=50,
        pady=30
    )

    back_button = ctk.CTkButton(
        main_frame,
        text="← Back",
        width=100,
        height=35,
        corner_radius=9,
        fg_color=WHITE,
        hover_color=BLUE_LIGHT,
        border_width=1,
        border_color=BORDER,
        text_color=TEXT,
        command=home_screen
    )

    back_button.pack(
        anchor="w",
        pady=(0, 15)
    )

    heading = ctk.CTkLabel(
        main_frame,
        text="Enter Issue Details",
        font=ctk.CTkFont(
            size=32,
            weight="bold"
        ),
        text_color=TEXT
    )

    heading.pack(
        pady=(0, 5)
    )

    model_label = ctk.CTkLabel(
        main_frame,
        text=f"Using {model_name}",
        font=ctk.CTkFont(
            size=16
        ),
        text_color=MUTED
    )

    model_label.pack(
        pady=(0, 20)
    )

    form_frame = ctk.CTkFrame(
        main_frame,
        fg_color=WHITE,
        corner_radius=18,
        border_width=1,
        border_color=BORDER
    )

    form_frame.pack(
        padx=120,
        fill="x"
    )

    category_values = [
        "infrastructure",
        "utilities",
        "cleanliness",
        "safety",
        "public_services",
        "other"
    ]

    category = ctk.CTkOptionMenu(
        form_frame,
        values=category_values,
        width=500,
        height=45,
        corner_radius=10,
        fg_color=BLUE,
        button_color=BLUE_DARK,
        button_hover_color=BLUE_DARK
    )

    category.pack(
        pady=(22, 8)
    )

    subcategory_values = {
        "infrastructure": [
            "pothole",
            "broken road",
            "damaged footpath",
            "open drain",
            "broken bridge",
            "road construction",
            "broken divider"
        ],

        "utilities": [
            "water leakage",
            "power outage",
            "street light issue",
            "damaged electric pole",
            "damaged water pipeline"
        ],

        "cleanliness": [
            "garbage",
            "overflowing dustbin",
            "plastic waste",
            "sewage",
            "dirty road",
            "open dumping"
        ],

        "safety": [
            "traffic signal issue",
            "unsafe crossing",
            "illegal parking",
            "stray animals",
            "broken safety barrier"
        ],

        "public_services": [
            "public toilet",
            "park maintenance",
            "government office",
            "bus stop",
            "drinking water facility"
        ],

        "other": [
            "other"
        ]
    }

    subcategory = ctk.CTkOptionMenu(
        form_frame,
        values=subcategory_values["infrastructure"],
        width=500,
        height=45,
        corner_radius=10,
        fg_color=BLUE_MID,
        button_color=BLUE_DARK,
        button_hover_color=BLUE_DARK
    )

    subcategory.pack(
        pady=8
    )

    def update_subcategories(choice):
        if choice not in subcategory_values:
            return

        values = subcategory_values[choice]

        subcategory.configure(
            values=values
        )

        subcategory.set(
            values[0]
        )

    category.configure(
        command=update_subcategories
    )

    state = ctk.CTkOptionMenu(
        form_frame,
        values=[
            "uttar pradesh"
        ],
        width=500,
        height=45,
        corner_radius=10,
        fg_color=BLUE,
        button_color=BLUE_DARK,
        button_hover_color=BLUE_DARK
    )

    state.pack(
        pady=8
    )

    city = ctk.CTkOptionMenu(
        form_frame,
        values=[
            "aligarh"
        ],
        width=500,
        height=45,
        corner_radius=10,
        fg_color=BLUE_MID,
        button_color=BLUE_DARK,
        button_hover_color=BLUE_DARK
    )

    city.pack(
        pady=8
    )

    locality = ctk.CTkOptionMenu(
        form_frame,
        values=[
            "civil lines",
            "dodhpur",
            "amu campus",
            "center point",
            "quarsi",
            "jamalpur",
            "ramghat road",
            "sir syed nagar",
            "upper kot",
            "begpur",
            "delhi gate",
            "shamshad market",
            "doharra"
        ],
        width=500,
        height=45,
        corner_radius=10,
        fg_color=BLUE,
        button_color=BLUE_DARK,
        button_hover_color=BLUE_DARK
    )

    locality.pack(
        pady=8
    )

    issue_age = ctk.CTkOptionMenu(
        form_frame,
        values=[
            "today",
            "1-3 days",
            "4-7_days",
            "1-4_weeks",
            "more than 1 month"
        ],
        width=500,
        height=45,
        corner_radius=10,
        fg_color=BLUE_MID,
        button_color=BLUE_DARK,
        button_hover_color=BLUE_DARK
    )

    issue_age.pack(
        pady=(8, 22)
    )

    category.set("infrastructure")
    subcategory.set("pothole")
    locality.set("jamalpur")
    issue_age.set("more than 1 month")

    result_label = ctk.CTkLabel(
        main_frame,
        text="--%",
        font=ctk.CTkFont(
            size=42,
            weight="bold"
        ),
        text_color=BLUE_DARK
    )

    result_label.pack(
        pady=(20, 2)
    )

    result_text = ctk.CTkLabel(
        main_frame,
        text="Delay Risk",
        font=ctk.CTkFont(
            size=16,
            weight="bold"
        ),
        text_color=MUTED
    )

    result_text.pack()

    message_label = ctk.CTkLabel(
        main_frame,
        text="Select all details and predict.",
        font=ctk.CTkFont(
            size=14
        ),
        text_color=MUTED
    )

    message_label.pack(
        pady=(5, 0)
    )

    predict_button = ctk.CTkButton(
        main_frame,
        text="PREDICT DELAY RISK",
        width=300,
        height=52,
        corner_radius=12,
        font=ctk.CTkFont(
            size=17,
            weight="bold"
        ),
        fg_color=BLUE,
        hover_color=BLUE_DARK,
        command=lambda: show_prediction(
            model,
            category.get(),
            subcategory.get(),
            state.get(),
            city.get(),
            locality.get(),
            issue_age.get(),
            result_label,
            message_label
        )
    )

    predict_button.pack(
        pady=15
    )


def show_graphs():
    clear_screen()

    heading = ctk.CTkLabel(
        app,
        text="Research & Model Graphs",
        font=ctk.CTkFont(
            size=32,
            weight="bold"
        ),
        text_color=BLUE_DARK
    )

    heading.pack(
        pady=(25, 5)
    )

    subtitle = ctk.CTkLabel(
        app,
        text="AWARE Data Analysis",
        font=ctk.CTkFont(
            size=15
        ),
        text_color=MUTED
    )

    subtitle.pack(
        pady=(0, 15)
    )

    graph_frame = ctk.CTkScrollableFrame(
        app,
        fg_color=BG_COLOR
    )

    graph_frame.pack(
        fill="both",
        expand=True,
        padx=40,
        pady=5
    )

    graph_data = [
        (
            "Reports by Locality",
            "Bar_Graph_Areas.png"
        ),
        (
            "Distribution of Issue Age",
            "Bar_Graph_IssueAge.png"
        ),
        (
            "Random Forest Feature Importance",
            "Feature_Importance.png"
        ),
        (
            "Reports by Category",
            "Pipe_Chart_Categary.png"
        ),
        (
            "Distribution of Report Submission Time",
            "Histogram_Time.png"
        )
    ]

    graph_images = []

    for title, filename in graph_data:

        path = os.path.join(
            GRAPH_DIR,
            filename
        )

        graph_card = ctk.CTkFrame(
            graph_frame,
            fg_color=WHITE,
            corner_radius=18,
            border_width=1,
            border_color=BORDER
        )

        graph_card.pack(
            fill="x",
            padx=20,
            pady=15
        )

        graph_title = ctk.CTkLabel(
            graph_card,
            text=title,
            font=ctk.CTkFont(
                size=20,
                weight="bold"
            ),
            text_color=TEXT
        )

        graph_title.pack(
            pady=(18, 10)
        )

        if os.path.exists(path):

            try:
                with Image.open(path) as original_image:
                    image = original_image.copy()

                image.thumbnail(
                    (850, 500)
                )

                graph_image = ctk.CTkImage(
                    light_image=image,
                    dark_image=image,
                    size=image.size
                )

                graph_images.append(
                    graph_image
                )

                graph_label = ctk.CTkLabel(
                    graph_card,
                    text="",
                    image=graph_image
                )

                graph_label.pack(
                    pady=(0, 20)
                )

            except Exception:
                error_label = ctk.CTkLabel(
                    graph_card,
                    text="Unable to load this graph.",
                    text_color=ERROR,
                    font=ctk.CTkFont(
                        size=14,
                        weight="bold"
                    )
                )

                error_label.pack(
                    pady=(0, 20)
                )

        else:
            error_label = ctk.CTkLabel(
                graph_card,
                text=f"Graph file not found:\n{path}",
                text_color=ERROR,
                font=ctk.CTkFont(
                    size=14,
                    weight="bold"
                )
            )

            error_label.pack(
                pady=(0, 20)
            )

    graph_frame.graph_images = graph_images

    back_button = ctk.CTkButton(
        app,
        text="← Back to Home",
        width=150,
        height=40,
        corner_radius=10,
        fg_color=BLUE,
        hover_color=BLUE_DARK,
        command=home_screen
    )

    back_button.pack(
        pady=15
    )


home_screen()

app.mainloop()