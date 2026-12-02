"""Build the plain-language project guide PDF."""
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

PROJECT = Path(sys.argv[1])
FIG = PROJECT / "outputs" / "figures"
OUT = PROJECT / "Project_Explained.pdf"

pdfmetrics.registerFont(TTFont("UI", "C:/Windows/Fonts/segoeui.ttf"))
pdfmetrics.registerFont(TTFont("UI-B", "C:/Windows/Fonts/segoeuib.ttf"))
pdfmetrics.registerFont(TTFont("UI-I", "C:/Windows/Fonts/segoeuii.ttf"))
pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-B", italic="UI-I", boldItalic="UI-B")

INK, BLUE, SOFT, LINE = colors.HexColor("#1f2933"), colors.HexColor("#1f4e79"), colors.HexColor("#eef4fa"), colors.HexColor("#c5d3e0")
GREEN = colors.HexColor("#eaf5ee")
S = {
    "title": ParagraphStyle("title", fontName="UI-B", fontSize=28, leading=34, textColor=BLUE, alignment=TA_CENTER),
    "sub": ParagraphStyle("sub", fontName="UI", fontSize=13, leading=19, textColor=INK, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="UI-B", fontSize=18, leading=23, textColor=BLUE, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="UI-B", fontSize=13, leading=17, textColor=BLUE, spaceBefore=12, spaceAfter=5),
    "h3": ParagraphStyle("h3", fontName="UI-B", fontSize=11, leading=15, textColor=INK, spaceBefore=8, spaceAfter=3),
    "p": ParagraphStyle("p", fontName="UI", fontSize=10.5, leading=15.5, textColor=INK, spaceAfter=6),
    "li": ParagraphStyle("li", fontName="UI", fontSize=10.5, leading=15, textColor=INK),
    "cell": ParagraphStyle("cell", fontName="UI", fontSize=9.2, leading=12.5, textColor=INK),
    "head": ParagraphStyle("head", fontName="UI-B", fontSize=9.2, leading=12.5, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="UI-I", fontSize=9, leading=12, textColor=colors.HexColor("#52606d"), alignment=TA_CENTER, spaceAfter=10),
    "box": ParagraphStyle("box", fontName="UI", fontSize=10.3, leading=15, textColor=INK),
}
WIDTH = A4[0] - 4 * cm
story = []


def h1(t):
    story.append(PageBreak())
    story.append(Paragraph(t, S["h1"]))


def h2(t):
    story.append(Paragraph(t, S["h2"]))


def h3(t):
    story.append(Paragraph(t, S["h3"]))


def p(t):
    story.append(Paragraph(t, S["p"]))


def bullets(items):
    story.append(ListFlowable([ListItem(Paragraph(i, S["li"]), leftIndent=14) for i in items], bulletType="bullet",
                              bulletFontSize=7, bulletOffsetY=-2, leftIndent=14))
    story.append(Spacer(1, 6))


def box(label, text, fill=SOFT):
    t = Table([[Paragraph(f"<b>{label}</b> {text}", S["box"])]], colWidths=[WIDTH])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), fill), ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story.extend([t, Spacer(1, 8)])


def simple(text):
    box("In simple words:", text)


def found(text):
    box("What we found:", text, GREEN)


def table(rows, widths):
    data = [[Paragraph(c, S["head"]) for c in rows[0]]] + [[Paragraph(str(c), S["cell"]) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), BLUE), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story.extend([t, Spacer(1, 10)])


def figure(name, caption, width=1.0, max_h=11.5 * cm):
    path = FIG / f"{name}.png"
    iw, ih = ImageReader(str(path)).getSize()
    w = WIDTH * width
    h = w * ih / iw
    if h > max_h:
        w, h = w * max_h / h, max_h
    story.append(KeepTogether([Image(str(path), width=w, height=h, hAlign="CENTER"), Spacer(1, 3),
                               Paragraph(caption, S["cap"])]))


# ------------------------------------------------------------------ cover
story += [Spacer(1, 5.5 * cm), Paragraph("Retail Intelligence System", S["title"]), Spacer(1, 14),
          Paragraph("The whole project explained in simple words", S["sub"]), Spacer(1, 30),
          Paragraph("One mini project for two subjects", S["sub"]),
          Paragraph("<b>Knowledge Discovery</b> (24AM5PEKDD) and <b>Data Analysis and Visualization</b> (24AM5PCDAV)", S["sub"]),
          Spacer(1, 30),
          Paragraph("What we built · which dataset we used · what every step does and why ·<br/>how each part matches the syllabus · "
                    "what we found · questions you may be asked", S["sub"])]

# ------------------------------------------------------------------ 1
h1("1. The project in one minute")
p("Imagine you own an online shop that sells gifts and home items. Every time someone buys something, the shop saves a "
  "line in a file: which product, how many, at what price, when, and who bought it. After two years that file has more "
  "than a million lines. Nobody can read a million lines. So the shop owner still does not know simple things:")
bullets(["Which products do people buy <b>together</b>?", "What <b>kinds of customers</b> do we have, and which ones matter most?",
         "<b>When</b> do we sell the most (which month, day, hour)?", "<b>Where</b> (which countries) does the money come from?",
         "What does a customer buy <b>next</b> after a first order?"])
p("Our project takes that big messy file and answers these five questions. We call it a <b>Retail Intelligence System</b> "
  "because it turns raw shop data into knowledge the shop can act on.")
h2("What we actually made")
table([["Thing", "What it is"],
       ["6 notebooks", "Step-by-step Python files (Jupyter notebooks). Each one does one part of the work and shows its tables and charts."],
       ["1 data warehouse", "A small database file (SQLite) where the sales are stored in an organised shape called a star schema."],
       ["1 dashboard", "A web page (made with Streamlit) with filters, maps and charts that anyone can click on."],
       ["44 charts", "Every chart saved as a picture in outputs/figures, ready to paste into the report and slides."],
       ["1 test form", "A sheet of tasks and rating questions to test the dashboard with classmates."]], [0.24, 0.76])
h2("The story the project tells")
p("Everything supports one business story: <b>what sells together, who our customers are, and where and when to focus.</b> "
  "Each section ends with a business insight, which means an action the shop could take, for example “sell these three "
  "teacups as a set” or “send a win-back offer to customers who stopped buying”.")
simple("We took a shop’s sales history, cleaned it, stored it neatly, searched it for patterns, grouped the customers, and "
       "then showed everything as charts and a clickable dashboard.")

# ------------------------------------------------------------------ 2
h1("2. The two subjects and how one project covers both")
p("The project was planned so that one piece of work earns marks in two subjects. The two subjects look at the same data "
  "from two sides.")
table([["", "Knowledge Discovery (KDD)", "Data Analysis and Visualization (DAV)"],
       ["Main question", "How do we <b>find hidden knowledge</b> in a large amount of data?", "How do we <b>explore data and show it</b> so people understand it?"],
       ["Typical work", "Cleaning, data warehouse, pattern mining, clustering", "Statistics, charts, maps, dashboards, testing if charts are easy to use"],
       ["In our project", "Notebooks 01, 03, 04, 05", "Notebooks 01, 02, 06 and the dashboard (app.py)"],
       ["Output", "Rules, sequences, customer segments, outliers", "Charts, the dashboard, the usability test"]], [0.18, 0.41, 0.41])
p("They fit together like this: <b>KDD produces the knowledge</b> (for example “these customers form a group”), and "
  "<b>DAV shows that knowledge</b> (for example a coloured scatter plot of the groups). Notebook 01 belongs to both, "
  "because both subjects start with understanding and cleaning the data.")
h2("Which unit is covered where")
table([["Subject · unit", "Syllabus topics", "Where in the project"],
       ["KDD Unit 1", "KDD process, kinds of knowledge, data types, data quality, cleaning, integration, reduction, transformation, similarity and distance, data mining and society", "Notebook 01"],
       ["KDD Unit 2", "Data warehouse, OLAP operations, data cube, cube computation", "Notebook 03"],
       ["KDD Unit 3", "Frequent patterns, association rules, closed and maximal itemsets, constraints, multi-level and sequential patterns", "Notebook 04"],
       ["KDD Units 4–5", "Clustering methods (partitioning, hierarchical, density, grid, probabilistic), evaluation, high-dimensional data, bi-clustering, graph clustering", "Notebook 05"],
       ["DAV Unit 1", "Steps of analysis, how data is collected, structured vs unstructured, quantitative vs qualitative, univariate vs multivariate", "Notebooks 01 and 02"],
       ["DAV Unit 2", "Error types, missing data, string handling, wrangling, full exploratory data analysis", "Notebooks 01 and 02"],
       ["DAV Unit 3", "Basic charts, Gestalt principles, information overload, visualization reference model, visual analytics", "Notebook 06 and dashboard"],
       ["DAV Unit 4", "Trees, networks, clusters, multi-dimensional data, text, metaphor, misleading charts, interaction", "Notebook 06 and dashboard"],
       ["DAV Unit 5", "Maps, vector fields, simulation, collaborative visualization, evaluating visualizations", "Notebook 06, dashboard, usability test form"]],
      [0.17, 0.55, 0.28])

# ------------------------------------------------------------------ 3
h1("3. The dataset")
p("We used <b>Online Retail II</b>. It is a free, public dataset from the UCI Machine Learning Repository (a well-known "
  "university website for practice data). It is real data from a UK online shop that sells gifts and home items. Many of "
  "its customers are small shops that buy in bulk (wholesale).")
table([["Fact", "Value"],
       ["Size", "1,067,371 rows (lines of sales) and 8 columns; about 45 MB"], ["Time covered", "1 December 2009 to 9 December 2011 (about two years)"],
       ["File", "One Excel file with two sheets: 525,461 rows (2009–2010) and 541,910 rows (2010–2011)"],
       ["Licence", "CC BY 4.0, free to use for study if you name the source"]], [0.3, 0.7])
h2("The 8 columns, one by one")
table([["Column", "What it means", "Type of data"],
       ["Invoice", "The bill number. All lines with the same number belong to one order. If it starts with the letter C, the order was cancelled.", "Category (a label, not a quantity)"],
       ["StockCode", "The product’s code, like 85123A.", "Category"],
       ["Description", "The product’s name, like WHITE HANGING HEART T-LIGHT HOLDER.", "Text (unstructured)"],
       ["Quantity", "How many units were bought in that line.", "Number (whole numbers)"],
       ["InvoiceDate", "Date and time of the order.", "Date-time"],
       ["Price", "Price of one unit in British pounds (£).", "Number (decimals)"],
       ["Customer ID", "A 5-digit number for the customer. No names.", "Category (a number used as a label)"],
       ["Country", "The customer’s country.", "Category"]], [0.16, 0.56, 0.28])
simple("One line of the file = one product inside one order. Many lines with the same invoice number make one basket.")
h2("Why this dataset is a good choice for both subjects")
bullets(["<b>Invoices become baskets.</b> One invoice = one shopping basket. That is exactly what pattern mining needs.",
         "<b>Customers become clusters.</b> With a customer ID we can describe each customer and group similar ones.",
         "<b>Dates give time analysis</b> (years, months, days, hours, and the order of purchases). <b>Countries give maps.</b> Product names give a word cloud.",
         "<b>It is messy.</b> It has cancelled orders, negative quantities and missing customer IDs. That is good, because it lets us show real cleaning."])

# ------------------------------------------------------------------ 4
h1("4. Tools we used and why")
table([["Tool", "What it is", "What we used it for"],
       ["Python", "The programming language", "Everything"],
       ["pandas", "A library for working with tables", "Loading, cleaning, grouping and summarising the data"],
       ["NumPy / SciPy", "Maths libraries", "Statistics, distances, the dendrogram"],
       ["matplotlib / seaborn", "Chart libraries (static pictures)", "All the charts in the notebooks"],
       ["plotly", "Chart library (interactive)", "Charts in the dashboard that you can hover over and zoom"],
       ["scikit-learn", "Machine learning library", "Clustering, scaling, PCA, evaluation scores"],
       ["mlxtend", "Pattern mining library", "FP-Growth and association rules"],
       ["prefixspan", "Sequence mining library", "Finding the order in which things are bought"],
       ["networkx", "Graph library", "The product network and its communities"],
       ["wordcloud / squarify", "Small chart libraries", "The word cloud and the treemap"],
       ["SQLite", "A database stored in a single file", "The data warehouse"],
       ["Streamlit", "A tool that turns a Python file into a web page", "The dashboard"]], [0.2, 0.36, 0.44])
h2("How the folder is organised")
table([["Folder or file", "What is inside"],
       ["notebooks/", "The six notebooks, with their tables and charts already inside"],
       ["app.py", "The dashboard"],
       ["data/", "The data files: the raw download, clean.parquet (cleaned sales), customers.parquet (one row per customer), warehouse.db (the warehouse)"],
       ["outputs/", "Result files (rules.csv, sequences.csv and so on) and the figures folder with 44 charts"],
       ["src/", "The Python source of each notebook and the script that rebuilds them"],
       ["docs/usability_test.md", "The test form for classmates"],
       ["README.md", "Short instructions to run and deploy"]], [0.28, 0.72])
p("The notebooks must run in order, because each one uses files made by the one before: 01 makes the clean data, 03 makes "
  "the warehouse, 04 makes the rules, 05 makes the customer segments, and 06 and the dashboard use all of them.")

# ------------------------------------------------------------------ 5
h1("5. Notebook 01: understanding and cleaning the data")
p("<b>Subjects:</b> KDD Unit 1, DAV Units 1 and 2. <b>Goal:</b> turn the messy raw file into a clean file that every later step can trust.")
h2("Step 1. Business questions and the KDD process")
p("We first wrote the five business questions from Section 1. Then we listed the steps of the <b>KDD process</b>, which "
  "is the standard recipe for finding knowledge in data:")
p("<b>select data → clean → combine → transform → mine → evaluate → present</b>")
simple("KDD is like cooking. You choose ingredients, wash them, mix them, cut them into the right shape, cook, taste, and serve. Mining is only the cooking step. Most of the work is the washing and cutting.")
h2("Step 2. Classifying every column")
p("For each column we wrote what kind of data it is (see the table in Section 3). Two ideas matter here:")
bullets(["<b>Quantitative vs qualitative.</b> Quantitative means a real number you can add (Quantity, Price). Qualitative means a label (Country, Invoice). Customer ID looks like a number but it is a label, because adding two customer IDs means nothing.",
         "<b>Structured vs unstructured.</b> The file is structured because it has fixed rows and columns. Only the product name is free text, which is unstructured."])
h2("Step 3. Checking what is wrong (data quality audit)")
table([["Problem found", "Rows", "% of all rows"],
       ["Exact duplicate rows", "34,335", "3.2%"], ["Lines of cancelled orders", "19,494", "1.8%"],
       ["Quantity zero or negative", "22,950", "2.2%"], ["Price zero or negative", "6,207", "0.6%"],
       ["Missing customer ID", "243,007", "22.8%"], ["Missing product name", "4,382", "0.4%"],
       ["Not a real product (postage, bank charges, manual adjustments)", "6,094", "0.6%"]], [0.6, 0.2, 0.2])
h2("Step 4. Cleaning, one step at a time")
table([["Cleaning step", "Rows left", "Why"],
       ["Start", "1,067,371", ""],
       ["Remove exact duplicates", "1,033,036", "The same line saved twice would count sales twice."],
       ["Remove cancelled orders", "1,013,932", "A cancelled order is not a sale."],
       ["Remove non-product codes", "1,009,141", "Postage and bank fees are not products people choose."],
       ["Remove quantity or price ≤ 0", "1,003,213", "These are returns, free samples or errors."],
       ["Remove extreme outliers", "1,003,026", "187 lines with absurd values, like one line for 80,995 units."]], [0.33, 0.17, 0.5])
p("In the end we kept <b>94%</b> of the rows: 1,003,026 clean sales lines, in 39,476 orders, for 4,706 products, 5,852 known customers and 43 countries.")
figure("01_cleaning_steps", "How many rows survive each cleaning step.", 0.8)
h3("Two decisions worth explaining")
bullets(["<b>Missing customer IDs.</b> About one line in five has no customer ID (guest buyers). We did <b>not</b> delete them, because the sale is real. We keep them for product analysis and leave them out only when we need to know the customer (clustering, sequences).",
         "<b>Outliers.</b> An outlier is a value far from the others. The usual rule (the IQR rule) marked 8% of lines, which is too many to be mistakes; they are just big wholesale orders. So we removed only the most extreme 0.01%. Real big spenders stay in, and we find them later with DBSCAN."])
h2("Step 5. Cleaning the text")
p("Product names had extra spaces, mixed capital letters and several spellings for the same product. We made everything "
  "upper case, removed extra spaces, and gave each product code its single most common name. Distinct names fell from 5,358 to 4,666.")
h2("Step 6. Making new columns (transformation)")
bullets(["<b>Revenue</b> = Quantity × Price. This is the money from one line.",
         "<b>Time columns</b> taken from the date: Year, Quarter, Month, Day of week, Hour.",
         "<b>ProductGroup.</b> We sorted 4,706 products into 11 groups by looking for keywords in the name (for example a name with MUG or CUP goes to Kitchen &amp; Dining; a name with BAG goes to Bags &amp; Luggage). This gives two levels: product → group."])
h2("Step 7. Normalisation")
p("Different columns have very different sizes. Spend can be £500,000 and number of orders can be 3. If we compare them "
  "directly, spend wins just because its numbers are bigger. Normalisation puts every column on the same scale.")
bullets(["<b>Min–max</b> scaling squeezes values between 0 and 1.", "<b>Z-score</b> scaling makes the average 0 and the spread 1.",
         "We also take the <b>logarithm</b> first, because a few huge customers stretch the scale."])
figure("01_normalisation", "The same spend column: raw, after min–max, after z-score.", 0.95)
h2("Step 8. How similar are two customers? (distance measures)")
table([["Measure", "What it compares", "Simple meaning"],
       ["Euclidean distance", "The customers’ numbers (orders, spend…)", "Straight-line distance, like on a map. Small = similar size and behaviour."],
       ["Cosine distance", "How much of each product they buy", "Do they buy the same mix, ignoring how much in total?"],
       ["Jaccard distance", "The set of products each bought", "Shared products ÷ all products either bought. Example from our data: two customers bought 382 and 959 products, 103 in common, 1,238 in total → similarity 103 ÷ 1,238 = 0.083."]], [0.2, 0.3, 0.5])
h2("Step 9. Privacy and ethics")
bullets(["There are no names or addresses, only customer numbers.", "We report groups, not one person’s shopping history.",
         "Segments should decide which offer to send, not give some people worse prices.",
         "More than 90% of orders are from the UK, so the findings describe UK buyers and may not hold elsewhere."])
found("One in five sales lines has no customer ID. If the shop asked guests to register at checkout, much more revenue would become visible to customer analysis.")

# ------------------------------------------------------------------ 6
h1("6. Notebook 02: exploring the data (EDA)")
p("<b>Subject:</b> DAV Unit 2. <b>Goal:</b> get to know the data with simple statistics and charts before doing anything clever. EDA means Exploratory Data Analysis.")
h2("Centre and spread")
table([["Term", "Simple meaning", "Order value in our data"],
       ["Mean", "The usual average: add everything, divide by the count", "£486"],
       ["Median", "The middle value when sorted", "£301"],
       ["Trimmed mean", "The average after throwing away the top 10% and bottom 10%", "£326"],
       ["Standard deviation", "How far values are from the mean, on average", "£1,090"],
       ["IQR", "The width of the middle half of the values", "£333"]], [0.22, 0.52, 0.26])
simple("The mean (£486) is much bigger than the median (£301). That happens when a few very large orders pull the average up. So the median describes a normal order better. Data shaped like this is called right-skewed.")
figure("02_centre_and_normality", "Left: mean, median and trimmed mean on the order value histogram.", 0.95)
h2("Distributions, counts and correlation")
bullets(["A <b>distribution</b> shows how often each value occurs (a histogram). Ours all have a long tail to the right.",
         "<b>Categorical counts</b> are simple counts per label: orders per country, per weekday, per hour.",
         "<b>Correlation</b> is a number from −1 to +1 saying how strongly two things move together. Number of orders and total spend have a correlation of 0.86 (strong). Recency and number of orders have −0.56 (customers who order often also ordered recently)."])
figure("02_correlation", "Correlation matrix per customer. Red = move together, blue = move in opposite directions.", 0.95)
h2("One, two and three variables at a time")
bullets(["<b>Univariate</b> = looking at one variable alone (a histogram of order value).",
         "<b>Bivariate</b> = two together (revenue by month; orders against spend).",
         "<b>Multivariate</b> = three or more together (product group × month × revenue). Some patterns only show up here."])
figure("02_trivariate", "Three variables at once. Left: Christmas products earn 73% of their revenue in September–November.", 1.0)
found("(1) A typical order is about £300. (2) The top 20% of customers bring 77% of customer revenue. (3) Every November sells about 2.2 times a normal month. "
      "(4) 64% of revenue is invoiced between 10 am and 3 pm, and there are almost no Saturday orders. (5) The UK places 92% of orders, but a few accounts in the Netherlands, Ireland and Australia place far bigger orders. "
      "(6) 28% of customers ordered only once.")

# ------------------------------------------------------------------ 7
h1("7. Notebook 03: the data warehouse and OLAP")
p("<b>Subject:</b> KDD Unit 2. <b>Goal:</b> store the sales in a shape that makes summary questions fast and easy.")
h2("What is a data warehouse?")
simple("A normal database is built for recording sales quickly. A data warehouse is built for asking questions about past sales, such as “revenue per country per quarter”. It is a library organised for readers, not for the person at the till.")
h2("The star schema")
p("We built the warehouse in SQLite using a <b>star schema</b>. It has one big table in the middle and small tables around it, which looks like a star.")
bullets(["The <b>fact table</b> (Fact_Sales) holds the events and numbers: one row per sales line, with quantity, price and revenue. It has 1,003,026 rows.",
         "The <b>dimension tables</b> describe the facts: <b>Dim_Time</b> (739 days), <b>Dim_Product</b> (4,706 products), <b>Dim_Customer</b> (5,853 rows, including one “Unknown” row for guests) and <b>Dim_Country</b> (43 countries).",
         "Each fact row points to its dimensions using <b>keys</b> (ID numbers)."])
figure("03_star_schema", "Our star schema: the fact table in the centre, four dimensions around it.", 0.8)
p("Dimensions have <b>levels</b> (called concept hierarchies): Day → Month → Quarter → Year; Product → Product group; Country → Region. These levels make the next part possible.")
h2("OLAP operations")
p("OLAP means Online Analytical Processing. It is a set of five standard ways to look at summarised data. We ran each one with an SQL query.")
table([["Operation", "Simple meaning", "What we did"],
       ["Roll-up", "Zoom out to less detail", "Month (25 rows) → quarter (9 rows) → year (3 rows)"],
       ["Drill-down", "Zoom in to more detail", "2011 → Q4 → November → each day. The busiest day was 14 Nov 2011 (£111,349)."],
       ["Slice", "Fix one dimension to one value", "Only Germany: product group × year"],
       ["Dice", "Pick a smaller block using several conditions", "Year 2011, three countries, three product groups"],
       ["Pivot", "Swap rows and columns", "Product group × quarter, then quarter × product group"]], [0.17, 0.33, 0.5])
figure("03_drill_down", "Drill-down: from the year 2011 into its quarters, months and days.", 1.0, 5.5 * cm)
h2("The data cube and its cuboids")
p("Think of a cube whose three edges are Year, Product group and Country. Each small cell holds the revenue for one "
  "combination. A <b>cuboid</b> is one way of summarising: by all three, by any two, by any one, or by none (the grand total). "
  "With 3 dimensions there are 2 × 2 × 2 = <b>8 cuboids</b>. We computed all 8; together they have 1,579 cells.")
figure("03_cuboid_lattice", "All 8 cuboids. Moving down = roll-up, moving up = drill-down.", 0.75, 7 * cm)
h2("The iceberg cube")
p("Most cells are tiny and uninteresting. An <b>iceberg cube</b> keeps only the cells above a minimum value, like the tip of an iceberg above water. With a threshold of £10,000:")
found("Only 102 of 947 cells (11%) pass the threshold, but they hold 94.9% of all revenue. So a manager needs to look at only a small part of the cube.")
figure("03_iceberg", "Cells sorted from largest to smallest. Only those above the red line are kept.", 0.8, 6 * cm)

# ------------------------------------------------------------------ 8
h1("8. Notebook 04: pattern mining")
p("<b>Subject:</b> KDD Unit 3. <b>Goal:</b> find products that are bought together, and the order in which things are bought.")
h2("Baskets, items and itemsets")
bullets(["A <b>basket</b> is one invoice (39,476 baskets). An <b>item</b> is one product.",
         "An <b>itemset</b> is a group of items, for example {pink teacup, green teacup}.",
         "An itemset is <b>frequent</b> if it appears in enough baskets. We required at least 1% of baskets (395 baskets)."])
h2("FP-Growth")
simple("FP-Growth is a fast method to find all frequent itemsets. It reads the data only twice and packs all baskets into a compact tree, so it does not have to test every possible combination.")
p("Result: 707 frequent single products and 1,364 frequent itemsets in total (540 pairs, 111 triples, 6 sets of four).")
h2("Association rules: support, confidence, lift")
p("A rule looks like <b>A → B</b>: “if a basket has A, it often has B too”. Three numbers measure a rule. Example from our data: Pink Regency Teacup → Green Regency Teacup.")
table([["Measure", "Simple meaning", "In the example"],
       ["Support", "How many of all baskets contain both A and B", "2.2% (864 baskets)"],
       ["Confidence", "Of the baskets with A, how many also have B", "84%"],
       ["Lift", "How many times more likely B is when A is there, compared with normal. 1 = no link; above 1 = real link.", "24.4"]], [0.18, 0.57, 0.25])
p("We found <b>997 rules</b> with confidence of at least 30%, with lift from 2.2 up to 51.4.")
figure("04_rules_scatter", "Every dot is one rule. Brighter colour = higher lift.", 0.9, 6.5 * cm)
found("The strongest rules connect colour or design versions of the same product: the three Poppy’s Playhouse sets, the three Regency teacups, lunch bags in different prints. 83% of single-product rules stay inside one product group.")
h2("Closed and maximal itemsets")
p("The list of frequent itemsets repeats itself: if {A, B, C} is frequent, then {A, B} is too. Two shorter summaries exist:")
bullets(["<b>Closed</b>: no bigger set has exactly the same count. Nothing is lost.",
         "<b>Maximal</b>: no bigger set is frequent at all. The shortest summary."])
p("We got 1,364 frequent, 1,364 closed and 990 maximal itemsets. Almost every set is closed, because with 39,000 baskets two sets rarely have exactly the same count.")
h2("Constraint-based mining")
p("Often we do not want all rules, only those that meet a condition. We tried three kinds:")
bullets(["<b>Must contain a chosen product.</b> We took the best-seller, White Hanging Heart T-Light Holder (in 13.8% of baskets), and mined only its baskets. Its top partner is the Red Hanging Heart T-Light Holder, in 22.7% of its baskets.",
         "<b>Price condition.</b> Only products costing £3 or more: 97 rules.",
         "<b>Condition on the result.</b> Only rules that lead to a Christmas product: 13 rules."])
h2("Multi-level patterns")
p("We can look for patterns at two levels: product groups (level 1) and single products (level 2). Groups appear in most baskets, so they need a high threshold (25%). Single products are rare, so they need a low one (1%). Using 25% for single products finds nothing. This is why lower levels get a lower threshold.")
h2("Sequential patterns with PrefixSpan")
simple("Association rules ignore time. A sequential pattern cares about order: “first this, later that”. PrefixSpan is the method that finds such ordered patterns.")
p("For each of 4,229 customers with at least two orders, we listed their orders by date and labelled each order with its main product group. PrefixSpan found 116 patterns.")
found("Customers come back for the same kind of thing. If one order was mainly bags, a later bag order is 2.3 times more likely than usual. So follow-up emails should show new items from the group the customer bought last.")
figure("04_sequences", "Left: chance that a later order is led by the column group, given an earlier order led by the row group.", 1.0, 6.5 * cm)
h2("The product network and frequent subgraphs")
p("We drew products as dots and connected two products if a rule links them. This network has 221 products and 356 links.")
p("<b>Frequent subgraph mining</b> looks for small shapes that repeat across many graphs. The full method is very hard, so we did a simpler, honest version: we built one network per month (24 months) and looked for <b>triangles</b> (three products all linked to each other) that appear again and again.")
found("49 triangles appear in at least half of the months. The top one (three lunch bag designs) appears in 20 of 24 months. These are safe bundles to sell all year.")
figure("04_copurchase_network", "The largest connected part of the product network. Colour = product group.", 0.85, 9 * cm)

# ------------------------------------------------------------------ 9
h1("9. Notebook 05: grouping customers (clustering)")
p("<b>Subject:</b> KDD Units 4 and 5. <b>Goal:</b> put similar customers into groups, called segments, so each group can be treated differently.")
simple("Clustering means the computer puts similar things together without being told the groups in advance. It is like sorting a pile of mixed buttons by look, with no labels.")
h2("RFM: three numbers that describe a customer")
table([["Letter", "Name", "Meaning"],
       ["R", "Recency", "Days since the customer’s last order. Lower is better."],
       ["F", "Frequency", "How many orders the customer placed."],
       ["M", "Monetary", "Total money the customer spent."]], [0.12, 0.2, 0.68])
h2("How many groups? Elbow, silhouette, Davies–Bouldin")
bullets(["<b>Elbow method.</b> Try 2, 3, 4… groups and plot how tight the groups are. Where the line bends like an elbow, more groups stop helping much.",
         "<b>Silhouette score</b> (−1 to 1, higher is better). Is each customer closer to its own group than to the next one?",
         "<b>Davies–Bouldin score</b> (lower is better). How much do the groups overlap?"])
p("The silhouette was best for 2 groups, but 2 groups only say “active” and “not active”, which is not useful. The elbow is at 4, so we chose <b>4 groups</b>.")
figure("05_choose_k", "The three scores for 2 to 10 groups. The red line marks our choice of 4.", 1.0, 5 * cm)
h2("The methods we tried")
table([["Method", "Family", "How it works, simply", "Result on our data"],
       ["k-means", "Partitioning", "Pick 4 centre points; put each customer with the nearest centre; move the centres; repeat.", "Best scores. Used for the final segments."],
       ["Hierarchical (Ward)", "Hierarchical", "Start with every customer alone; keep joining the two closest groups. The joining history is drawn as a tree (dendrogram).", "Balanced groups, slightly lower score."],
       ["BIRCH", "Hierarchical, for big data", "First squeeze customers into small summaries, then cluster the summaries.", "5,852 customers squeezed into 160 summaries."],
       ["DBSCAN", "Density-based", "Groups are crowded areas. Points in empty areas are called noise (outliers). No need to choose the number of groups.", "2 dense areas plus 107 outliers."],
       ["Grid", "Grid-based", "Cut the space into small boxes; keep boxes with many customers; join boxes that touch.", "343 boxes, 55 dense, all joined into one mass."],
       ["GMM", "Probabilistic", "Assume groups are bell-shaped clouds. Each customer gets a probability for every group instead of one fixed label.", "8% of customers sit on a border between groups."]], [0.16, 0.15, 0.42, 0.27])
figure("05_dendrogram", "The dendrogram. Cutting it at the red line gives 4 groups.", 1.0, 5.5 * cm)
figure("05_methods_pca", "All six methods drawn in the same picture. Black crosses are outliers.", 0.9, 9.5 * cm)
h3("Other terms in this notebook")
bullets(["<b>BIC</b> is a score for choosing how many bell-shaped clouds GMM should use. It rewards a good fit and punishes too many parts. Lower is better. In our data it kept improving with more parts, which tells us the customers form one continuous cloud, not clearly separate groups.",
         "<b>Probabilistic hierarchical clustering</b> is on the syllabus but no common Python library has it. We explained the idea in the notebook and used GMM as our practical probabilistic method.",
         "<b>PCA</b> squeezes many columns into two new ones (PC1 and PC2) that keep most of the information, so we can draw a flat picture. In ours, PC1 means customer value and PC2 mostly means recency."])
h2("The four final segments")
table([["Segment", "Customers", "Days since last order", "Orders", "Spend", "Share of revenue", "What to do"],
       ["Champions", "1,179 (20%)", "16", "13", "£4,904", "74%", "Personal service, early access. Do not lose them."],
       ["Recent / promising", "1,252 (21%)", "24", "3", "£716", "6%", "Encourage a second and third order."],
       ["At risk", "1,452 (25%)", "184", "4", "£1,454", "16%", "Win-back offer."],
       ["Lost / one-time", "1,969 (34%)", "401", "1", "£273", "4%", "Cheap email only."]], [0.15, 0.13, 0.12, 0.09, 0.1, 0.11, 0.3])
p("(Days, orders and spend are the middle values, the medians, of each segment.)")
figure("05_segments", "The four segments. Right: share of customers against share of revenue.", 1.0, 5.2 * cm)
h2("The outliers (big spenders)")
found("DBSCAN marked 107 customers as outliers. That is under 2% of customers, but they bring about 31% of customer revenue. Their typical spend is £16,460, against £840 for the others. These accounts need personal attention.")
h2("High-dimensional data, bi-clustering and communities")
bullets(["<b>High-dimensional clustering.</b> Instead of 3 numbers per customer, we described 3,086 customers by which of 300 products they bought (300 columns, 87% zeros). With so many columns every customer looks equally far from every other. After PCA reduced it to 10 columns, the silhouette score improved from 0.12 to 0.27.",
         "<b>Bi-clustering</b> groups rows and columns at the same time: it finds groups of customers together with the products they like. We found 5 blocks, such as bag buyers, cake-case and baking buyers, and heart-decoration buyers.",
         "<b>Community detection</b> is clustering for a network. On the product network it found 49 tight product families (modularity 0.91; this score runs up to 1 and higher means cleaner groups)."])
figure("05_biclusters", "Bi-clustering: the same table before and after reordering. The dark blocks are customer groups with their favourite products.", 0.9, 6.5 * cm)

# ------------------------------------------------------------------ 10
h1("10. Notebook 06: the visualization gallery")
p("<b>Subject:</b> DAV Units 3, 4 and 5. <b>Goal:</b> use every chart type on the syllabus on a question it suits.")
h2("Unit 3: the eight basic charts")
table([["Chart", "Good for", "Our question"],
       ["Bar chart", "Comparing things", "Which 10 products earn the most?"],
       ["Stacked bar", "Comparing things and their parts", "Revenue by country, split by segment"],
       ["Line chart", "Change over time", "Monthly revenue"],
       ["Histogram", "How one number is spread", "Order value"],
       ["Pie chart", "A few parts of one whole", "Share of customers per segment"],
       ["Frequency polygon", "A histogram drawn as a line, to compare groups", "Orders per hour of day"],
       ["Box plot", "Middle, spread and outliers per group", "Spend per segment"],
       ["Scatter plot", "The link between two numbers", "Recency against spend"]], [0.22, 0.38, 0.4])
figure("06_unit3_a", "Bar, stacked bar, line and histogram.", 1.0, 10 * cm)
figure("06_unit3_b", "Pie, frequency polygon, box plot and scatter.", 1.0, 10 * cm)
h3("Gestalt principles and information overload")
p("Gestalt principles describe how our eyes group things. We used them on purpose:")
bullets(["<b>Similarity.</b> Same colour = same thing. Each segment has one colour in every chart.",
         "<b>Proximity.</b> Things placed close together are read as a group.",
         "<b>Figure and ground.</b> The important bar is coloured; the others are grey.",
         "<b>Avoiding overload.</b> We show only the top 10 or top 6, use few colours, and write values on the bars."])
h3("The visualization reference model")
p("This is a standard picture of how data becomes a chart: <b>raw data → data tables → visual structures → views</b>, with the user able to change each step. In our project: the Excel file → the clean file and warehouse → bars, maps and networks → the dashboard pages. Because clustering and rule mining feed the charts, and the user steers with filters, it is called <b>visual analytics</b>.")
figure("06_reference_model", "The reference model applied to our project.", 1.0, 5 * cm)
h2("Unit 4: special kinds of data")
table([["Data type", "Chart we made", "What it shows"],
       ["Trees", "Treemap and dendrogram", "Revenue by product group as rectangles; groups joined by similar seasons"],
       ["Graphs and networks", "Co-purchase network", "Products linked when bought together"],
       ["Clusters", "Scatter in PCA space", "The four segments as coloured dots"],
       ["Many dimensions", "Parallel coordinates and radar chart", "All numbers of a segment in one picture"],
       ["Text", "Word cloud", "Most common words in product names (Bag, Red, Retrospot, Heart…)"],
       ["Metaphor", "Calendar heatmap", "Daily revenue laid out like a wall calendar"]], [0.2, 0.3, 0.5])
figure("06_trees", "Treemap (left) and dendrogram (right).", 1.0, 6 * cm)
figure("06_clusters_multidim", "Clusters, parallel coordinates and radar chart of the segments.", 1.0, 5.5 * cm)
figure("06_wordcloud", "Word cloud of product names.", 0.85, 5 * cm)
figure("06_calendar_heatmap", "Calendar heatmap. Each small square is one day.", 1.0, 5.5 * cm)
h3("Misleading and honest charts")
p("We drew the same numbers twice. A bar chart whose axis does not start at zero makes a 1.1% fall in revenue look like a crash. A 3-D pie makes front slices look bigger. The honest versions start at zero and use plain labelled bars.")
figure("06_misleading_vs_honest", "Left: misleading. Right: honest.", 0.95, 9 * cm)
h2("Unit 5: maps, movement and simulation")
bullets(["<b>Choropleth map.</b> A world map where each country is coloured by revenue. Because the UK is so much bigger, we used a log colour scale so other countries stay visible. The interactive map is in the dashboard.",
         "<b>Quiver plot (vector field).</b> A chart of arrows. We compared each customer’s position in the first year and the second year. Arrows show the average direction customers moved. Of 2,701 customers active in both years, 41% moved towards higher value.",
         "<b>What-if simulation.</b> We asked: what if we give a discount on the green teacup to people who buy the pink one? The computer repeats the scenario 2,000 times with random variation (a Monte Carlo simulation).",
         "<b>3-D scatter.</b> Customers as points in the three RFM directions. Truly volumetric data does not exist in retail, so this is only a demonstration."])
figure("06_quiver", "Quiver plot: average movement of customers between the two halves of the data.", 0.8, 8 * cm)
figure("06_whatif_simulation", "The promotion simulation. Red = loses money.", 1.0, 5.5 * cm)
found("The discount loses money. 864 of the 1,033 baskets with the pink teacup already have the green one, so the discount is mostly given to people who would buy anyway. It is better to sell the teacups as a full-price set.")

# ------------------------------------------------------------------ 11
h1("11. The dashboard (app.py)")
p("The dashboard is a web page made with Streamlit. You start it with the command <b>streamlit run app.py</b> and it opens in the browser. On the left are filters; every page reacts to them.")
table([["Part", "What you can do there"],
       ["Filters (left side)", "Choose a date range, countries, customer segments and product groups. A switch removes the UK so that other countries become visible."],
       ["Top row", "Five key numbers: revenue, orders, customers, average order value, products sold"],
       ["Overview", "Revenue over time (choose year, quarter, month, week or day), a weekday × hour heatmap, the world map, a treemap"],
       ["Products &amp; rules", "Top products, a searchable table of the association rules with sliders, the product network, the “what comes next” heatmap"],
       ["Customers", "Segment shares, radar chart, cluster scatter where you can switch between the six methods, box plot, list of big-spender outliers"],
       ["OLAP explorer", "Choose rows, columns and a measure to build your own pivot table; set an iceberg threshold"],
       ["What-if simulation", "Choose a rule, set discount and expected uplift, see whether the promotion pays"],
       ["About", "A short explanation of the project"]], [0.24, 0.76])
h2("Interaction techniques (DAV Unit 4)")
bullets(["<b>Filter:</b> sidebar, sliders, search box.", "<b>Zoom:</b> drag on a chart, scroll on the map, click into the treemap.",
         "<b>Details on demand:</b> hover over any point to see its values.", "<b>Roll-up and drill-down:</b> the time level buttons and the OLAP explorer."])
h2("Collaborative visualization and evaluation (DAV Unit 5)")
p("If the dashboard is put on Streamlit Cloud (a free hosting service), it gets one web link that many people can open at once. That is the collaborative part. To evaluate it, the file docs/usability_test.md gives 7 tasks (for example “Which month had the highest revenue?”) and a rating form for 5 to 10 classmates. You then report how many tasks people completed, how long they took and their ratings.")

# ------------------------------------------------------------------ 12
h1("12. All the main results on one page")
table([["Question", "Answer from our project"],
       ["How much data?", "1,067,371 raw rows → 1,003,026 clean rows (94% kept), £19.2 million of revenue, 39,476 orders"],
       ["What sells together?", "997 rules. The strongest link versions of the same design: teacups, lunch bags, playhouse sets. 49 three-product bundles hold in most months."],
       ["Who are the customers?", "Four segments. Champions are 20% of customers and bring 74% of customer revenue. 107 outlier accounts bring about 31%."],
       ["When do we sell?", "November is about 2.2 times a normal month. 64% of revenue comes between 10 am and 3 pm on weekdays."],
       ["Where?", "The UK has 85% of revenue. Ireland, the Netherlands, Germany and France follow. A few export accounts place very large orders."],
       ["What next?", "Customers return to the same product group; a bag order makes a later bag order 2.3 times more likely."],
       ["Does discounting a strong rule pay?", "No. Most buyers already take both products."]], [0.28, 0.72])
h2("Business recommendations")
bullets(["Sell colour and design variants as sets, and show “complete the set” at checkout.",
         "Give the Champions and the 107 big accounts personal attention.",
         "Send win-back offers to the At-risk segment.",
         "Prepare stock and staff for September to November; put Christmas items online by late August.",
         "Send marketing emails on weekday mornings.",
         "Ask guest buyers to register, so their purchases can be analysed.",
         "Do not discount products that already sell together."])
h2("Honest limits (say these in the report)")
bullets(["Probabilistic hierarchical clustering is only explained in theory; GMM is used in practice.",
         "Frequent subgraph mining is simplified to repeating triangles and cliques.",
         "Volumetric data is only shown at demo level (quiver, simulation, 3-D scatter).",
         "The customer data forms one continuous cloud, so the segments are useful regions, not naturally separate groups. DBSCAN and the grid method show this.",
         "Product groups were made from keywords in product names, so some products are in the wrong group.",
         "The simulation rests on simple assumptions."])
h2("Still to do by hand")
bullets(["Run the usability test with 5 to 10 classmates.", "Write the short case study on a news-media data story (Guardian or NYT).",
         "Write the report (Part A: KDD, Part B: DAV) and the slides.", "Put the dashboard on Streamlit Cloud and share the link."])

# ------------------------------------------------------------------ 13
h1("13. Questions you may be asked, with short answers")
qa = [
    ("Why did you choose this dataset?", "It is real, large and messy. Invoices work as baskets, customers can be clustered, dates give time analysis and countries give maps. So one dataset covers both subjects."),
    ("Why did you not delete rows with a missing customer ID?", "They are real sales. Deleting them would lose about a fifth of the data. We keep them for product analysis and leave them out only for customer analysis."),
    ("Why median instead of mean?", "The data is right-skewed. A few huge orders pull the mean up (£486), so the median (£301) describes a normal order better."),
    ("What is the difference between a fact table and a dimension table?", "The fact table stores the events and numbers (each sale). Dimension tables describe them (which day, product, customer, country)."),
    ("What is the difference between slice and dice?", "Slice fixes one dimension to one value. Dice selects a smaller block using conditions on several dimensions."),
    ("Why 8 cuboids?", "With 3 dimensions, each one is either used or not, so 2 × 2 × 2 = 8 ways to summarise."),
    ("What is an iceberg cube?", "A cube that stores only cells above a minimum value. In ours, 11% of cells hold 95% of revenue."),
    ("Why FP-Growth and not Apriori?", "Apriori creates and tests huge numbers of candidate sets and reads the data many times. FP-Growth reads it twice and uses a compact tree, so it is much faster on a million rows."),
    ("What does a lift of 24 mean?", "The second product is 24 times more likely to be in the basket when the first one is there than it normally is."),
    ("Can a rule have high confidence but be useless?", "Yes. If B is in almost every basket, confidence is high for any A. Lift corrects for this; a lift near 1 means no real link."),
    ("Why did you log-transform and scale before clustering?", "Spend has a long tail and much bigger numbers than the other columns. Without log and scaling, clustering would look only at spend."),
    ("Why 4 clusters when the silhouette prefers 2?", "Two clusters only split active from inactive customers. The elbow is at 4, and four segments are still easy to act on."),
    ("Why is DBSCAN’s result so different?", "DBSCAN looks for crowded areas separated by empty space. Our customers form one continuous cloud, so it finds little separation, but it is very good at finding outliers."),
    ("What is the difference between k-means and GMM?", "k-means gives each customer exactly one group. GMM gives a probability for each group, so it can say a customer is 60% one group and 40% another."),
    ("What is PCA used for here?", "To squeeze several columns into two so we can draw the clusters on a flat chart, and to reduce 300 product columns before clustering."),
    ("Why is a truncated axis misleading?", "In a bar chart the bar’s length carries the value. If the axis does not start at zero, small differences look huge."),
    ("Why a log scale on the map?", "The UK is so much larger than other countries that a normal scale would show one dark country and a blank world."),
    ("What makes the dashboard visual analytics?", "It combines automatic analysis (rules, clusters, outliers) with interaction (filters, sliders), so the user explores the results of the models and not only raw numbers."),
]
for q, a in qa:
    story.append(KeepTogether([Paragraph(f"<b>Q. {q}</b>", S["p"]), Paragraph(a, S["p"]), Spacer(1, 2)]))

# ------------------------------------------------------------------ 14
h1("14. Small dictionary")
glossary = [
    ("Association rule", "A statement “if A is in the basket, B is often too”."), ("Basket", "All products in one invoice."),
    ("BIC", "A score for choosing the number of groups in a GMM; lower is better."), ("Bi-clustering", "Grouping rows and columns of a table at the same time."),
    ("Choropleth", "A map where areas are coloured by a value."), ("Cluster", "A group of similar things found by the computer."),
    ("Confidence", "Of baskets with A, the share that also have B."), ("Cuboid", "One level of summary of a data cube."),
    ("Dendrogram", "A tree drawing that shows which groups were joined, in which order."), ("Dimension", "A way to describe a fact: time, product, customer, country."),
    ("EDA", "Exploratory data analysis: first look at data with statistics and charts."), ("Fact table", "The central table of a star schema holding the numbers."),
    ("Frequent itemset", "A set of products that appears in enough baskets."), ("IQR", "Width of the middle half of the values."),
    ("KDD", "Knowledge discovery in databases: the whole process from raw data to knowledge."), ("Lift", "How many times more likely B is when A is present."),
    ("Normalisation", "Putting columns on the same scale."), ("OLAP", "Standard ways to summarise and view data: roll-up, drill-down, slice, dice, pivot."),
    ("Outlier", "A value far away from the rest."), ("PCA", "A method that squeezes many columns into a few."),
    ("RFM", "Recency, Frequency, Monetary: three numbers describing a customer."), ("Segment", "A named group of customers."),
    ("Sequential pattern", "Things that happen in a common order over time."), ("Silhouette", "A score from −1 to 1 for how well separated clusters are."),
    ("Star schema", "A warehouse design with one fact table and several dimension tables."), ("Support", "The share of all baskets that contain an itemset."),
    ("Treemap", "A chart of nested rectangles whose area shows a value."),
]
table([["Term", "Meaning"]] + [list(g) for g in glossary], [0.26, 0.74])
p("<b>Data source:</b> Online Retail II, UCI Machine Learning Repository, CC BY 4.0. Chen, D. (2019). https://doi.org/10.24432/C5CG6D")


def footer(canvas, doc):
    if doc.page > 1:
        canvas.setFont("UI", 8.5)
        canvas.setFillColor(colors.HexColor("#7b8794"))
        canvas.drawString(2 * cm, 1.2 * cm, "Retail Intelligence System: the project explained in simple words")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                        title="Retail Intelligence System: the project explained in simple words", author="")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT, round(OUT.stat().st_size / 1e6, 1), "MB")
