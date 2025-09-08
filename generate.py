import json

def vector_type(type, size):
    return 'star::vec<' + type + ', ' + str(size) + '>'

def matrix_type(type, size):
    return 'star::mat<' + type + ", " + str(size) + '>'

def unroll_components(components, body_template, separator):
    result = ''
    for component in components:
        result += body_template.replace('${component}', component) + separator
    return result[:-len(separator)]

def generate_function(function_template, function_name, return_type, parameters, body, templated, constexpr, noexcept):
    result = function_template
    result = result.replace('${template}', "template<typename T>" if templated else "")
    result = result.replace('${constexpr}', "constexpr" if constexpr else "")
    result = result.replace('${noexcept}', "noexcept" if noexcept else "")
    result = result.replace('${function_name}', function_name)
    result = result.replace('${return_type}', return_type)
    result = result.replace('${parameters}', parameters)
    result = result.replace('${body}', body)
    return result.replace('  ', ' ').strip()

def format_types(template, type, scalar, bool):
    return template.replace('${type}', type).replace('${scalar}', scalar).replace('${bool_type}', bool)

def generate_templated_function(base_function_template, function_template, types, indent):
    result = ''
    scalar = 'T'

    templated = function_template['templated']
    constexpr = function_template['constexpr']
    noexcept = function_template['noexcept']

    for option in function_template['options']:
        option_value = option['option']
        function_name = option['name']

        for template in function_template['templates']:
            processedScalar = False

            for type in types:
                components = []
                type_str = 'T'
                bool_type = 'bool'
                if not templated:
                    type_str = 'float'
                
                if template['type'] == 'vec':
                    components = type['vector_components']
                    bool_type = 'star::bvec' + str(type['size'])
                    if templated:
                        type_str = vector_type('T', type['size'])
                    else:
                        type_str = 'star::vec' + str(type['size'])
                elif template['type'] == 'mat':
                    components = type['matrix_components']
                    bool_type = 'star::bmat' + str(type['size'])
                    if templated:
                        type_str = matrix_type('T', type['size'])
                    else:
                        type_str = 'star::mat' + str(type['size'])
                elif template['type'] == 'sca':
                    if(processedScalar):
                        continue
                    processedScalar = True

                return_type = format_types(template['return_type'], type_str, scalar, bool_type).replace('${option}', option_value)
                parameters = format_types(template['parameters'], type_str, scalar, bool_type).replace('${option}', option_value)
                body = format_types(template['body'], type_str, scalar, bool_type).replace('${option}', option_value)
                prefix = format_types(template['prefix'], type_str, scalar, bool_type).replace('${option}', option_value)
                suffix = format_types(template['suffix'], type_str, scalar, bool_type).replace('${option}', option_value)
                separator = format_types(template['separator'], type_str, scalar, bool_type).replace('${option}', option_value)
                unroll = template['unroll']
                
                function_body = prefix + (unroll_components(components, body, separator) if unroll else body) + suffix
                result += '\t' * indent + generate_function(base_function_template, function_name, return_type, parameters, function_body, templated, constexpr, noexcept) + '\n'

    return result


def generate(json_file, base_file, out_file):
    template = json.load(json_file)
    base_function_template = template['function_template']

    out_file.write(base_file.read())

    types = template['types']
    for function_template_name, function_template in template['operator_templates'].items():
        out_file.write(generate_templated_function(base_function_template, function_template, types, 0))
        out_file.write('\n')

    if 'templates' in template:
        out_file.write('namespace star {\n\n')
        for function_template_name, function_template in template['templates'].items():
            out_file.write(generate_templated_function(base_function_template, function_template, types, 1))
            out_file.write('\n')
        out_file.write('}\n')

with open('templates/template.json') as json_file, open('templates/base.hpp') as base_file, open('starmath.hpp', 'w') as out_file:
    generate(json_file, base_file, out_file)

with open('templates/template-little.json') as json_file, open('templates/base-little.hpp') as base_file, open('littlestarmath.hpp', 'w') as out_file:
    generate(json_file, base_file, out_file)