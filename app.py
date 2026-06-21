import os
import json
import pandas as pd
from flask import Flask, render_template, request, jsonify, session
from openai import OpenAI
import openpyxl
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
# Fixed secret key so user sessions survive server reloads/restarts.
# Change this to your own long random string.
app.secret_key = os.urandom(24)
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'xlsx', 'xls', 'csv'}

# Weka OpenAI API key yako halisi hapa chini
client = OpenAI(api_key="")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def df_to_records(df):
    """Convert a DataFrame to a list of JSON-safe dicts.
    Uses pandas' own to_json (NaN/NaT -> null) instead of .to_dict(), which can leave
    raw float('nan') in the output and break JSON.parse() on the client."""
    if df.empty:
        return []
    return json.loads(df.to_json(orient='records', date_format='iso'))


def coerce_value_for_column(df, col, raw):
    """Convert a raw string value (from a form input) into something compatible
    with the column's current dtype, widening the column to object dtype first
    so pandas never raises 'Invalid value ... for dtype' on assignment."""
    # Widen the column so any Python type can be assigned without dtype errors
    original_dtype = df[col].dtype
    df[col] = df[col].astype(object)

    if raw is None or (isinstance(raw, str) and raw.strip() == ''):
        return None

    try:
        if pd.api.types.is_integer_dtype(original_dtype):
            return int(float(raw))
        if pd.api.types.is_float_dtype(original_dtype):
            return float(raw)
        if pd.api.types.is_bool_dtype(original_dtype):
            return str(raw).strip().lower() in ('1', 'true', 'yes', 'ndiyo', 'ndio')
    except (ValueError, TypeError):
        pass

    return raw


def read_excel_data(filepath):
    """Read all sheets from Excel file and return structured data summary."""
    ext = filepath.rsplit('.', 1)[1].lower()
    sheets_info = {}

    if ext == 'csv':
        df = pd.read_csv(filepath)
        df.columns = [str(c).strip() for c in df.columns]

        sample_df = df.head(10).copy()
        sample_df.insert(0, '__idx__', sample_df.index)
        all_df = df.copy()
        all_df.insert(0, '__idx__', all_df.index)

        sheets_info['Sheet1'] = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
            'sample': df_to_records(sample_df),
            'stats': {},
            'all_data': df_to_records(all_df)
        }
        try:
            sheets_info['Sheet1']['stats'] = df.describe(include='all').fillna('').to_dict()
        except Exception:
            pass
    else:
        all_sheets = pd.read_excel(filepath, sheet_name=None)
        for sheet_name, df in all_sheets.items():
            df.columns = [str(c).strip() for c in df.columns]

            sample_df = df.head(10).copy()
            sample_df.insert(0, '__idx__', sample_df.index)
            all_df = df.copy()
            all_df.insert(0, '__idx__', all_df.index)

            sheets_info[sheet_name] = {
                'shape': df.shape,
                'columns': list(df.columns),
                'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
                'sample': df_to_records(sample_df),
                'stats': {},
                'all_data': df_to_records(all_df)
            }
            try:
                sheets_info[sheet_name]['stats'] = df.describe(include='all').fillna('').to_dict()
            except Exception:
                pass

    return sheets_info


def load_all_sheets(filepath):
    """Load every sheet of a file into a dict of {sheet_name: DataFrame}, with stripped column names."""
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'csv':
        df = pd.read_csv(filepath)
        df.columns = [str(c).strip() for c in df.columns]
        return {'Sheet1': df}
    else:
        all_sheets = pd.read_excel(filepath, sheet_name=None)
        for name, df in all_sheets.items():
            df.columns = [str(c).strip() for c in df.columns]
        return all_sheets


def save_all_sheets(filepath, sheets_dict):
    """Persist all sheets back to disk, preserving the original file type."""
    ext = filepath.rsplit('.', 1)[1].lower()
    if ext == 'csv':
        df = list(sheets_dict.values())[0]
        df.to_csv(filepath, index=False)
    else:
        with pd.ExcelWriter(filepath, engine='openpyxl', mode='w') as writer:
            for name, df in sheets_dict.items():
                df.to_excel(writer, sheet_name=name, index=False)


def build_data_context(sheets_info):
    """Build context string about the Excel data for the AI."""
    context_parts = []
    for sheet_name, info in sheets_info.items():
        rows, cols = info['shape']
        context_parts.append(f"\n### Sheet: '{sheet_name}' ({rows} rows × {cols} columns)")
        context_parts.append(f"Columns: {', '.join(info['columns'])}")
        type_info = [f"{col} ({dtype})" for col, dtype in info['dtypes'].items()]
        context_parts.append(f"Column types: {'; '.join(type_info)}")
        if info['sample']:
            context_parts.append("Sample rows (first 10):")
            for i, row in enumerate(info['sample'], 1):
                context_parts.append(f"  Row {i}: {json.dumps(row, ensure_ascii=False, default=str)}")
        if info['stats']:
            context_parts.append("Statistics summary available for numeric columns.")
    return '\n'.join(context_parts)


def estimate_tokens(text):
    return len(text) // 4


def get_full_data_for_query(sheets_info, query):
    """Return data within safe token budget."""
    MAX_DATA_TOKENS = 80000
    data_parts = []

    for sheet_name, info in sheets_info.items():
        rows, cols = info['shape']
        header = (
            f"\n### Sheet: '{sheet_name}' ({rows} rows x {cols} columns)\n"
            f"Columns: {', '.join(info['columns'])}\n"
            f"Types: {'; '.join(f'{c}({t})' for c, t in info['dtypes'].items())}\n"
        )
        data_parts.append(header)

        if info['stats']:
            try:
                stats_str = json.dumps(info['stats'], ensure_ascii=False, default=str)
                if len(stats_str) > 3000:
                    stats_str = stats_str[:3000] + "..."
                data_parts.append(f"Statistics: {stats_str}\n")
            except Exception:
                pass

        current_tokens = estimate_tokens('\n'.join(data_parts))
        remaining_tokens = MAX_DATA_TOKENS - current_tokens
        max_rows = min(rows, max(10, remaining_tokens // 30))

        if max_rows >= rows:
            data_parts.append(f"All {rows} rows:")
            for i, row in enumerate(info['all_data'], 1):
                data_parts.append(f"  {i}: {json.dumps(row, ensure_ascii=False, default=str)}")
        else:
            data_parts.append(f"Showing {max_rows} of {rows} rows (file too large for full load):")
            for i, row in enumerate(info['all_data'][:max_rows], 1):
                data_parts.append(f"  {i}: {json.dumps(row, ensure_ascii=False, default=str)}")
            data_parts.append(f"  ... ({rows - max_rows} more rows not shown)")

    return '\n'.join(data_parts)


SYSTEM_PROMPT = """You are an expert data analyst assistant for SoftRiver Consultancy & Technologies Ltd.
You help users analyze Excel/CSV data and provide business intelligence insights.

You have access to the full contents of the uploaded file. Answer questions accurately by analyzing the provided data.

**OUTPUT FORMAT RULES — VERY IMPORTANT:**
Determine the best output format based on the question:

1. **TABLE** — Use when showing lists of records, comparisons, rankings, or structured data
   Format: Return JSON with `type: "table"`, `headers: [...]`, `rows: [[...]]`, and `summary`

2. **CHART_DATA** — Use when showing trends, distributions, comparisons over time
   Format: Return JSON with `type: "chart"`, `chart_type: "bar|line|pie|doughnut"`, `labels: [...]`, `datasets: [{label, data, ...}]`, `summary`

3. **STATS** — Use when showing key metrics, KPIs, or summary statistics
   Format: Return JSON with `type: "stats"`, `metrics: [{label, value, description}]`, `summary`

4. **TEXT** — Use for explanations, insights, narrative answers
   Format: Return JSON with `type: "text"`, `content: "markdown text here"`, `summary`

5. **MIXED** — Use when combining multiple output types
   Format: Return JSON with `type: "mixed"`, `components: [{type, ...data}]`, `summary`

**ALWAYS return valid JSON only. No markdown backticks. No preamble. Pure JSON.**

Rules:
- Analyze ALL sheets when relevant unless a specific sheet is mentioned
- Be precise with numbers — calculate accurately
- If data is ambiguous, explain assumptions in summary
- Support Swahili and English questions equally
- For financial/numeric data, format numbers with commas
- Always include a `summary` field
"""


@app.route('/')
def index():
    session.clear()
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'Hakuna faili lililotumwa'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Chagua faili kwanza'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Aina ya faili haikusaidiwa. Tumia .xlsx, .xls, au .csv'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
    except Exception as e:
        return jsonify({'error': f'Imeshindwa kuhifadhi faili kwenye server: {str(e)}'}), 500

    try:
        sheets_info = read_excel_data(filepath)
        session['filepath'] = filepath
        session['filename'] = filename
        session['conversation'] = []

        sheets_summary = []
        for sheet_name, info in sheets_info.items():
            rows, cols = info['shape']
            sheets_summary.append({
                'name': sheet_name,
                'rows': rows,
                'cols': cols,
                'columns': info['columns']
            })

        return jsonify({
            'success': True,
            'filename': filename,
            'sheets': sheets_summary
        })
    except Exception as e:
        return jsonify({'error': f'Hitilafu kusoma faili: {str(e)}'}), 500


@app.route('/sheet_preview', methods=['POST'])
def sheet_preview():
    """Return preview of a specific sheet (first 10 rows)."""
    filepath = session.get('filepath')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Pakia faili la Excel kwanza'}), 400

    data = request.json
    sheet_name = data.get('sheet', '')

    try:
        sheets_info = read_excel_data(filepath)
        if sheet_name not in sheets_info:
            return jsonify({'error': f'Sheet "{sheet_name}" haikupatikana'}), 404

        info = sheets_info[sheet_name]
        rows, cols = info['shape']

        return jsonify({
            'success': True,
            'sheet': sheet_name,
            'columns': info['columns'],
            'sample': info['sample'],   # first 10 rows
            'rows': rows,
            'cols': cols
        })
    except Exception as e:
        return jsonify({'error': f'Hitilafu: {str(e)}'}), 500


@app.route('/sheet_search', methods=['POST'])
def sheet_search():
    """Search rows within a specific sheet across all columns."""
    filepath = session.get('filepath')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Pakia faili la Excel kwanza'}), 400

    data = request.json
    sheet_name = data.get('sheet', '')
    query = (data.get('query') or '').strip().lower()

    try:
        sheets = load_all_sheets(filepath)
        if sheet_name not in sheets:
            return jsonify({'error': f'Sheet "{sheet_name}" haikupatikana'}), 404

        df = sheets[sheet_name]

        if query:
            mask = df.apply(lambda row: row.astype(str).str.lower().str.contains(query, regex=False, na=False).any(), axis=1)
            result_df = df[mask]
        else:
            result_df = df

        total_matches = len(result_df)
        limited = result_df.head(200).copy()
        limited.insert(0, '__idx__', limited.index)
        records = df_to_records(limited)

        return jsonify({
            'success': True,
            'columns': list(df.columns),
            'rows': records,
            'total_matches': total_matches,
            'total_rows': len(df)
        })
    except Exception as e:
        return jsonify({'error': f'Hitilafu: {str(e)}'}), 500


@app.route('/sheet_row_update', methods=['POST'])
def sheet_row_update():
    """Edit an existing row in a sheet and persist it back to the file."""
    filepath = session.get('filepath')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Pakia faili la Excel kwanza'}), 400

    data = request.json
    sheet_name = data.get('sheet', '')
    row_index = data.get('row_index')
    values = data.get('values', {})

    if row_index is None:
        return jsonify({'error': 'row_index inahitajika'}), 400

    try:
        sheets = load_all_sheets(filepath)
        if sheet_name not in sheets:
            return jsonify({'error': f'Sheet "{sheet_name}" haikupatikana'}), 404

        df = sheets[sheet_name]
        row_index = int(row_index)
        if row_index < 0 or row_index >= len(df):
            return jsonify({'error': 'row_index si sahihi'}), 400

        for col, val in values.items():
            if col in df.columns:
                df.at[row_index, col] = coerce_value_for_column(df, col, val)

        sheets[sheet_name] = df
        save_all_sheets(filepath, sheets)

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': f'Hitilafu: {str(e)}'}), 500


@app.route('/sheet_row_insert', methods=['POST'])
def sheet_row_insert():
    """Append a new row to a sheet and persist it back to the file."""
    filepath = session.get('filepath')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Pakia faili la Excel kwanza'}), 400

    data = request.json
    sheet_name = data.get('sheet', '')
    values = data.get('values', {})

    try:
        sheets = load_all_sheets(filepath)
        if sheet_name not in sheets:
            return jsonify({'error': f'Sheet "{sheet_name}" haikupatikana'}), 404

        df = sheets[sheet_name]
        new_row = {}
        for col in df.columns:
            new_row[col] = coerce_value_for_column(df, col, values.get(col))
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        sheets[sheet_name] = df
        save_all_sheets(filepath, sheets)

        return jsonify({'success': True, 'row_index': len(df) - 1, 'rows': len(df)})
    except Exception as e:
        return jsonify({'error': f'Hitilafu: {str(e)}'}), 500


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '').strip()
    reply_to = data.get('reply_to', None)

    if not user_message:
        return jsonify({'error': 'Andika swali lako'}), 400

    filepath = session.get('filepath')
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'Pakia faili la Excel kwanza'}), 400

    conversation = session.get('conversation', [])

    try:
        sheets_info = read_excel_data(filepath)
        data_context = get_full_data_for_query(sheets_info, user_message)

        # Build message with optional reply context
        user_content = user_message
        if reply_to:
            user_content = f"[Kujibu jibu hili: \"{reply_to[:200]}...\"]\n\n{user_message}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Here is the Excel data you will analyze:\n{data_context}"}
        ]

        # Add conversation history (last 10 exchanges)
        for exchange in conversation[-10:]:
            messages.append({"role": "user", "content": exchange['user']})
            messages.append({"role": "assistant", "content": exchange['assistant']})

        messages.append({"role": "user", "content": user_content})

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=messages,
            temperature=0.1,
            max_tokens=4000
        )

        assistant_message = response.choices[0].message.content.strip()

        # Parse JSON response
        try:
            clean_msg = assistant_message
            if clean_msg.startswith('```'):
                clean_msg = clean_msg.split('\n', 1)[1]
                clean_msg = clean_msg.rsplit('```', 1)[0]
            result = json.loads(clean_msg)
        except json.JSONDecodeError:
            result = {"type": "text", "content": assistant_message, "summary": ""}

        conversation.append({
            'user': user_content,
            'assistant': assistant_message
        })
        session['conversation'] = conversation

        return jsonify({'success': True, 'result': result})

    except Exception as e:
        return jsonify({'error': f'Hitilafu: {str(e)}'}), 500


@app.route('/clear', methods=['POST'])
def clear_conversation():
    session['conversation'] = []
    return jsonify({'success': True})


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, port=5000)